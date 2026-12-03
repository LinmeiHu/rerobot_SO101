"""Run one supervised SO-101 Diffusion Policy episode on the follower arm."""
import argparse
import json
import signal
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import torch
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.utils.constants import ACTION, OBS_STATE

from capture_so101 import BASE, CALIBRATION, CAMERAS, PORT_IDS
from so101_action_chunks import AsyncActionChunks, Chunk
from test_elbow_follow import check_status, read, read_joints, require_safe_start, write
from train_so101_diffusion import read_episode, read_records

PERIOD = 1 / 30
# Narrow the allowed workspace to the five recent training demonstrations.
ENVELOPE_EPISODES = (3, 4, 5, 6, 7)
DATASET = BASE / "datasets" / "block_to_cup_follow10"


def stop_on_signal(signum, frame):
    raise KeyboardInterrupt


def wait_for_control_tick(deadline):
    now = time.monotonic()
    if now > deadline + PERIOD:
        deadline = now
    time.sleep(max(0.0, deadline - now))
    return deadline + PERIOD


def set_limits(bus, joints, saved):
    for joint in joints:
        # Feetech Phase bit 2 selects the fine speed unit.
        fine = read(bus, joint, "Phase") & 0x04
        units = 0.0146 if fine else 0.732
        speed = max(1, round(28 / (6 * units)))
        torque_cap = 150 if joint == "gripper" else 380
        for reg, value in (("Goal_Speed", speed), ("Torque_Limit", min(saved["Torque_Limit"][joint], torque_cap))):
            write(bus, joint, reg, value)
            if read(bus, joint, reg) != value:
                raise RuntimeError(f"{joint} {reg} readback mismatch")


def restore_limits(bus, joints, saved, result):
    for joint in joints:
        try:
            write(bus, joint, "Torque_Enable", 0)
        except (OSError, RuntimeError):
            continue
    result["torque_off"] = not any(read_joints(bus, joints, "Torque_Enable").values())
    if not result["torque_off"]:
        raise RuntimeError("Follower torque is still enabled. Switch off the follower power.")
    for register, values in saved.items():
        for joint, value in values.items():
            write(bus, joint, register, value)


def get_inputs(bus, joints, cameras):
    state = bus.sync_read("Present_Position", num_retry=1)
    positions = np.array([state[joint] for joint in joints], dtype=np.float32)
    views = {key: camera.read_latest(max_age_ms=150).copy() for key, camera in cameras.items()}
    observation = {OBS_STATE: torch.from_numpy(positions)}
    for key, image in views.items():
        observation[key] = torch.from_numpy(image).permute(2, 0, 1).float() / 255
    return positions, views, observation


def wrist_block(image):
    """Locate the purple block near the open jaws in the current wrist view."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (108, 43, 45), (155, 235, 220))
    mask[:150] = 0
    mask[:, :225] = 0
    mask[:, 530:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if 55 <= width <= 200 and 55 <= height <= 175 and area >= max(3000, .55 * width * height):
            candidates.append((area, (x + width / 2, y + height / 2, width, height)))
    return max(candidates)[1] if candidates else None


def block_between_jaws(box):
    return box is not None and 340 <= box[0] <= 455 and 322 <= box[1] <= 430


def constrain_goal(proposed, current, previous, path, low, high, tracking_limit):
    lower = np.maximum.reduce([low, previous - 2, current - tracking_limit])
    upper = np.minimum.reduce([high, previous + 2, current + tracking_limit])
    if (lower > upper).any():
        raise RuntimeError("关节跟踪滞后，步幅与跟踪限制没有交集")
    target = proposed.clip(lower, upper)
    if np.abs(path - current).max(axis=1).min() > 14:
        raise RuntimeError("从臂姿势超出近期示范覆盖范围")
    if np.abs(path - target).max(axis=1).min() <= 12:
        return target, False
    # Project onto the intersection with a single observed six-joint pose's corridor.
    corridor_low = np.maximum(path - 12, lower)
    corridor_high = np.minimum(path + 12, upper)
    valid = (corridor_low <= corridor_high).all(axis=1)
    if not valid.any():
        raise RuntimeError("步幅范围内没有符合示范约束的关节目标")
    choices = np.clip(target, corridor_low[valid], corridor_high[valid])
    return choices[np.square(choices - target).sum(axis=1).argmin()], True


class GraspGuide:
    """Use one successful demonstration as the reference for precise contact and release."""

    EPISODE = 9
    GRASP_FRAME = 253
    RELEASE_FRAME = 354
    END_FRAME = 382

    def __init__(self, episode):
        self.pose = episode[OBS_STATE].numpy()
        self.action = episode[ACTION].numpy()
        self.frame = 0.0
        self.grasp_started = None
        self.grasp_aligned_at = None
        self.contact_started = None
        self.contact_opening = None
        self.grasped = False

    def add_entry(self, current, path):
        # Join the approach above the mat while the shoulder remains folded.
        if not (-105 <= current[1] <= -90 and 70 <= current[2] <= 103 and 45 <= current[3] <= 100):
            raise RuntimeError("当前关节不在高位起步区域")
        if np.max(np.abs(path - current), axis=1).min() > 6:
            raise RuntimeError("当前姿势偏离已有示范")
        for index in range(40):
            delta = self.pose[index] - current
            entry = np.linspace(current, self.pose[index], max(2, int(np.ceil(np.abs(delta).max())) + 1))
            if all(np.abs(path - pose).max(axis=1).min() <= 8 for pose in entry):
                self.pose = np.concatenate((entry[:-1], self.pose[index:]))
                self.action = np.concatenate((entry[:-1], self.action[index:]))
                shift = len(entry) - 1 - index
                self.GRASP_FRAME += shift
                self.RELEASE_FRAME += shift
                self.END_FRAME += shift
                return {"entry_steps": len(entry) - 1, "joined_reference_frame": index}
        raise RuntimeError("没有找到位于示范范围内的高位起步路径")

    def next_goal(self, desired, current, wrist, now):
        index = int(self.frame)
        reference = self.pose[index].copy()
        # Permit small policy corrections on the approach and transport, tapering at contact.
        corrections = np.clip(desired[:5] - reference[:5], -1.5, 1.5)
        if index < self.GRASP_FRAME - 15 or self.GRASP_FRAME + 24 < index < self.RELEASE_FRAME - 16:
            reference[:5] += corrections * .65
        reference[5] = self.pose[index, 5] if index < self.GRASP_FRAME else self.action[index, 5]
        info = {"reference_frame": index}

        if index == self.GRASP_FRAME and not self.grasped:
            if self.grasp_started is None:
                reference[5] = 41
                if np.max(np.abs(current[:5] - reference[:5])) > 2.5 or current[5] < 33:
                    self.grasp_aligned_at = None
                    return reference, info
                if self.grasp_aligned_at is None:
                    self.grasp_aligned_at = now
                if now - self.grasp_aligned_at < .30:
                    return reference, info
                box = wrist_block(wrist)
                info["wrist_block"] = box
                if not block_between_jaws(box):
                    raise RuntimeError(f"腕部画面未确认方块已进入两爪之间 {box}")
                self.grasp_started = now
            reference[5] = 1.2
            if 16 <= current[5] <= 24:
                if self.contact_started is None or abs(current[5] - self.contact_opening) > 1.2:
                    self.contact_started = now
                    self.contact_opening = current[5]
                if now - self.contact_started > .25:
                    self.grasped = True
                    self.frame += 1
                    info["grasp_contact"] = True
            else:
                self.contact_started = None
            if now - self.grasp_started > 2.4 or current[5] < 10:
                raise RuntimeError(f"闭爪后未确认夹住方块，开度 {current[5]:.1f}")
            return reference, info

        # A previous short grasp-to-lift delay is preserved by the reference sequence.
        if self.grasped and index < self.RELEASE_FRAME:
            if current[5] < 11:
                raise RuntimeError("抬升或搬运时夹爪开度下降，疑似方块滑落")
            reference[5] = 1.2
            info["phase"] = "lift_and_transfer"
        if index >= self.RELEASE_FRAME:
            info["over_cup"] = True
        approaching = index < self.GRASP_FRAME
        opening_ready = not approaching or abs(current[5] - reference[5]) < 5
        if opening_ready and np.max(np.abs(current[:5] - reference[:5])) < (4 if approaching else 9):
            self.frame = min(self.frame + .70, self.END_FRAME)
        return reference, info


@torch.inference_mode()
def rollout(args, result, images):
    policy = DiffusionPolicy.from_pretrained(args.checkpoint, local_files_only=True).to("mps").eval()
    pre, post = make_pre_post_processors(policy.config, args.checkpoint)
    workspace_dataset = args.workspace_dataset or DATASET
    records = read_records(workspace_dataset)
    if args.workspace_dataset:
        training_config = json.loads((args.checkpoint.resolve().parents[1] / "run.json").read_text())
        if (BASE / training_config["dataset"]).resolve() != workspace_dataset.resolve():
            raise RuntimeError("控制范围数据集与模型训练记录不一致")
        envelope_ids = training_config["train_episodes"]
    else:
        envelope_ids = ENVELOPE_EPISODES
    demo = [read_episode(workspace_dataset, records[i])[OBS_STATE].numpy() for i in envelope_ids]
    guide = None
    if args.guided:
        guide_records = read_records(DATASET) if args.workspace_dataset else records
        episode = read_episode(DATASET, guide_records[GraspGuide.EPISODE])
        guide = GraspGuide(episode)
        demo.append(episode[OBS_STATE].numpy())
        result["guidance"] = {"reference_episode": GraspGuide.EPISODE, "reference_grasp_frame": guide.GRASP_FRAME}
        if args.resume_grasp:
            guide.frame = float(guide.GRASP_FRAME)
            result["guidance"]["resumed_at_grasp"] = True
    path = np.concatenate(demo)[::2]
    starts = np.stack([item[0] for item in demo])
    low, high = path.min(axis=0) - 2, path.max(axis=0) + 2
    serial = PORT_IDS["follower"]
    arm = SO101Follower(SO101FollowerConfig(
        port=f"/dev/cu.usbmodem{serial}", id=f"follower_{serial}", calibration_dir=CALIBRATION,
        use_degrees=False,
    ))
    bus = arm.bus
    joints = list(bus.motors)
    result["joints"] = joints
    with ExitStack() as stack:
        bus.connect()
        stack.callback(bus.disconnect, disable_torque=False)
        require_safe_start(bus, "从臂", joints, driving=True)
        cameras = {}
        for name, settings in CAMERAS.items():
            camera = OpenCVCamera(OpenCVCameraConfig(
                warmup_s=2, **{k: v for k, v in settings.items() if k != "type"},
            ))
            camera.connect()
            stack.callback(camera.disconnect)
            cameras[f"observation.images.{name}"] = camera
        current, views, observation = get_inputs(bus, joints, cameras)
        images.append((0, views))
        result["start"] = current.tolist()
        if args.resume_grasp:
            reference = guide.pose[guide.GRASP_FRAME]
            if np.max(np.abs(reference[:5] - current[:5])) > 7 or current[5] < 30:
                raise RuntimeError(f"当前姿势或夹爪开度偏离已停下的抓取位 {current.round(1).tolist()}")
        elif args.guided_entry:
            result["guidance"].update(guide.add_entry(current, path))
        else:
            if np.max(np.abs(starts[:, :5] - current[:5]), axis=1).min() > 14:
                raise RuntimeError(f"当前姿势不在近期示范的起始位置附近 {current.round(1).tolist()}")
            if guide and np.max(np.abs(guide.pose[0, :5] - current[:5])) > 19:
                raise RuntimeError(f"当前姿势偏离引导示范起点 {current.round(1).tolist()}")

        @torch.inference_mode()
        def predict(previous, observation):
            batch = {k: torch.stack([previous[k], v]).unsqueeze(0) for k, v in observation.items()}
            return post(policy.predict_action_chunk(pre(batch))).cpu().numpy()[0]

        # Warm up before arming and seed the asynchronous controller.
        warmup = predict(observation, observation)
        if not np.isfinite(warmup).all():
            raise RuntimeError("模型预热输出异常")
        hold = np.repeat(current[None, :], len(warmup), axis=0)
        chunks = AsyncActionChunks(predict, Chunk(0, time.monotonic(), hold))
        stack.callback(chunks.close)
        # Verify the asynchronous worker can keep its deadline before enabling torque.
        previous = observation
        chunks.active = Chunk(0, time.monotonic(), hold)
        result["async_preflight"] = []
        ticks = []
        deadline = time.monotonic() + PERIOD
        for frame in range(30):
            tick = time.monotonic()
            ticks.append(tick)
            _, _, observation = get_inputs(bus, joints, cameras)
            _, timing = chunks.step(frame, tick, previous, observation)
            previous = observation
            if timing["inference_ms"] is not None:
                result["async_preflight"].append(timing["inference_ms"])
            deadline = wait_for_control_tick(deadline)
        periods = 1000 * np.diff(ticks)
        result["preflight_timing"] = {"median_period_ms": float(np.median(periods)),
                                      "p95_period_ms": float(np.percentile(periods, 95))}
        if len(result["async_preflight"]) < 7:
            raise RuntimeError("后台推理预检无法持续按时返回动作块")
        if not args.execute:
            result["status"] = "ready"
            return

        # Use a fresh frame counter when enabled; the preflight used only read-only observations.
        chunks.close(wait=True)
        chunks = AsyncActionChunks(predict, Chunk(0, time.monotonic(), hold))
        stack.callback(chunks.close)
        raw = require_safe_start(bus, "从臂", joints, driving=True)
        saved = {reg: read_joints(bus, joints, reg) for reg in ("Goal_Speed", "Torque_Limit")}
        stack.callback(restore_limits, bus, joints, saved, result)
        set_limits(bus, joints, saved)
        for joint in joints:
            write(bus, joint, "Goal_Position", raw[joint])
            if read(bus, joint, "Goal_Position") != raw[joint]:
                raise RuntimeError(f"{joint} initial hold readback mismatch")
        check_status(bus, "从臂", joints)
        present_raw = read_joints(bus, joints, "Present_Position")
        if any(abs(present_raw[j] - raw[j]) > 5 for j in joints):
            raise RuntimeError("启动前姿势发生变化")
        bus.enable_torque(num_retry=1)
        if not all(read_joints(bus, joints, "Torque_Enable").values()):
            raise RuntimeError("启动时部分舵机未启用")
        if args.close_start_gripper:
            # Match the training start while leaving the five arm joints at the verified hold pose.
            deadline = time.monotonic() + 2.2
            while current[5] > 6:
                if time.monotonic() >= deadline or (args.output / "STOP").exists():
                    raise RuntimeError("起始夹爪开度未复位")
                check_status(bus, "从臂", joints)
                bus.write("Goal_Position", "gripper", 3.0, num_retry=1)
                time.sleep(PERIOD)
                new_state, views, observation = get_inputs(bus, joints, cameras)
                if np.max(np.abs(current[:5] - new_state[:5])) > 4:
                    raise RuntimeError("夹爪复位时其他关节发生移动")
                current = new_state
            hold = np.repeat(current[None, :], len(warmup), axis=0)
        print("从臂已启动，执行一次策略。", flush=True)

        start = time.monotonic()
        chunks.active = Chunk(0, start, hold)
        previous = observation
        last_goal = current
        last_reference_frame = -1
        last_reference_progress = start
        deadline = start + PERIOD
        for i in range(round(args.seconds / PERIOD)):
            tick = time.monotonic()
            elapsed = tick - start
            if elapsed >= args.seconds or (args.output / "STOP").exists():
                break
            current, views, observation = get_inputs(bus, joints, cameras)
            if i % 4 == 0:
                check_status(bus, "从臂", joints)
            desired, chunk_timing = chunks.step(i, tick, previous, observation)
            previous = observation
            proposed = desired
            stage = {}
            if guide:
                proposed, stage = guide.next_goal(desired, current, views["observation.images.wrist"], tick)
                index = stage["reference_frame"]
                if index != last_reference_frame:
                    last_reference_progress = tick
                    last_reference_frame = index
                elif tick - last_reference_progress > 4:
                    raise RuntimeError(f"引导动作停滞在示范第 {index} 帧")
            if not np.isfinite(proposed).all() or time.monotonic() - tick > .20:
                raise RuntimeError("策略输出异常或控制循环超时")
            goal, projected = constrain_goal(proposed, current, last_goal, path, low, high, 8 if guide else 5)
            stage["corridor_projected"] = projected
            bus.sync_write("Goal_Position", dict(zip(joints, goal.tolist())), num_retry=1)
            last_goal = goal
            result["trace"].append({
                "t": round(elapsed, 4), "state": current.tolist(), "policy": desired.tolist(), "goal": goal.tolist(),
                **stage, **chunk_timing,
            })
            if guide and guide.frame >= guide.END_FRAME and current[5] > 32:
                break
            if i % 8 == 0:
                images.append((elapsed, views))
            deadline = wait_for_control_tick(deadline)
        if (args.output / "STOP").exists():
            result["status"] = "stop_file"
        elif guide and guide.frame >= guide.END_FRAME and current[5] > 32:
            result["status"] = "guided_sequence_end"
        else:
            result["status"] = "time_limit"
        # Preserve the endpoint even when the final control tick fell between samples.
        _, views, _ = get_inputs(bus, joints, cameras)
        images.append((time.monotonic() - start, views))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=18, choices=range(5, 36))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--guided", action="store_true", help="Add a recorded reference and wrist-camera grasp check")
    parser.add_argument("--guided-entry", action="store_true", help="Join the demonstrated approach from a verified folded pose")
    parser.add_argument("--workspace-dataset", type=Path, help="Derive the allowed workspace from this model's training episodes")
    parser.add_argument("--close-start-gripper", action="store_true", help="Close an empty gripper at the verified start pose")
    parser.add_argument("--resume-grasp", action="store_true", help="Continue after realigning at the stopped grasp pose")
    args = parser.parse_args()
    if args.guided_entry and (not args.guided or args.close_start_gripper or args.resume_grasp):
        parser.error("--guided-entry requires a full guided rollout from the measured opening")
    if args.close_start_gripper and args.resume_grasp:
        parser.error("--close-start-gripper is only for an empty gripper at the start pose")
    if args.resume_grasp and not args.guided:
        parser.error("--resume-grasp requires --guided")
    args.output.mkdir(parents=True, exist_ok=False)
    signal.signal(signal.SIGTERM, stop_on_signal)
    torch.manual_seed(101)
    torch.set_num_threads(2)
    result, images = {"status": "starting", "trace": [], "torque_off": None}, []
    try:
        rollout(args, result, images)
    except KeyboardInterrupt:
        result["status"] = "interrupted"
    except Exception as error:
        result.update(status="error", error=str(error))
        raise
    finally:
        result["camera_samples"] = []
        for i, (elapsed, views) in enumerate(images):
            sample = {"t": round(elapsed, 4)}
            for key, rgb in views.items():
                name = key.rsplit(".", 1)[-1]
                image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                file = f"{i:04d}_{name}.jpg"
                if cv2.imwrite(str(args.output / file), image):
                    sample[name] = file
            result["camera_samples"].append(sample)
        (args.output / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"{result['status']} | controls={len(result['trace'])} | torque_off={result['torque_off']}", flush=True)


if __name__ == "__main__":
    main()
