"""Train and evaluate a LeRobot Diffusion Policy on local SO-101 demonstrations."""
import argparse
import json
import math
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_STATE
from torch.nn import functional as F

CAMERAS = ("observation.images.top", "observation.images.wrist")
TRAIN_EPISODES = tuple(range(1, 8))
EVAL_EPISODES = (8, 9)
SEED = 101
# Frame intervals reviewed against both camera feeds, from approach through release.
MOTION_SEGMENTS = {4: (36, 562), 5: (114, 519), 6: (93, 640), 7: (25, 389)}
ACTION_LEAD = 9
GRIPPER_LEAD = 2


def read_records(root):
    metadata = {}
    for file in sorted(root.glob("meta/episodes/**/*.parquet")):
        for record in pq.read_table(file).to_pylist():
            metadata[record["episode_index"]] = record
    return metadata


def read_episode(root, record):
    file = root / f"data/chunk-{record['data/chunk_index']:03d}/file-{record['data/file_index']:03d}.parquet"
    table = pq.read_table(file, columns=[OBS_STATE, ACTION, "episode_index", "frame_index"])
    episode = record["episode_index"]
    rows = table.filter(np.array(table["episode_index"]) == episode)
    if len(rows) != record["length"] or list(rows["frame_index"].to_pylist()) != list(range(len(rows))):
        raise ValueError(f"Invalid joint data for episode {episode}")
    result = {key: torch.tensor(rows[key].to_pylist(), dtype=torch.float32) for key in (OBS_STATE, ACTION)}
    if any(value.shape != (len(rows), 6) or not value.isfinite().all() for value in result.values()):
        raise ValueError(f"Invalid joint values for episode {episode}")
    return result


def copy_frame_arrays(root, record, camera, indices):
    prefix = f"videos/{camera}"
    file = root / f"{prefix}/chunk-{record[f'{prefix}/chunk_index']:03d}/file-{record[f'{prefix}/file_index']:03d}.mp4"
    with av.open(str(file)) as container:
        stream = container.streams.video[0]
        if (stream.width, stream.height, float(stream.average_rate)) != (640, 480, 30.0):
            raise ValueError(f"Unexpected format in {file}")
        wanted = iter(sorted(indices))
        index = next(wanted, None)
        if index is None:
            return
        start = record[f"{prefix}/from_timestamp"]
        # Seek to an earlier keyframe when episodes share an MP4 file.
        seek_s = max(0, start + index / 30 - 0.1)
        if seek_s:
            container.seek(math.floor(seek_s / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            timestamp = frame.time - start
            decoded_index = round(timestamp * 30)
            if decoded_index > index:
                raise ValueError(f"Missing requested frame {index} in {file}, decoded {decoded_index}")
            if decoded_index == index:
                yield frame.to_ndarray(format="rgb24")
                index = next(wanted, None)
            if index is None:
                break
        if index is not None:
            raise ValueError(f"Missing requested frame {index} in {file}")


def train_statistics(episodes):
    stats = {}
    for key in (OBS_STATE, ACTION):
        data = torch.cat([item[key] for item in episodes.values()])
        if (data.amax(dim=0) == data.amin(dim=0)).any():
            raise ValueError(f"A joint has no measured range in {key}")
        stats[key] = {"min": data.amin(dim=0), "max": data.amax(dim=0)}
    for camera in CAMERAS:
        stats[camera] = {
            "mean": torch.tensor([.485, .456, .406]).view(3, 1, 1),
            "std": torch.tensor([.229, .224, .225]).view(3, 1, 1),
        }
    return stats


@torch.no_grad()
def cache_vision(root, records, episodes, policy, stats, device, segments):
    encoder = policy.diffusion.rgb_encoder.eval().requires_grad_(False)
    for episode, data in episodes.items():
        n = len(data[ACTION])
        first, end = segments.get(episode, (0, n))
        features = []
        for camera in CAMERAS:
            mean, std = (stats[camera][key].to(device) for key in ("mean", "std"))
            encoded, pending = [], []
            for frame in copy_frame_arrays(root, records[episode], camera, range(first, end)):
                pending.append(frame)
                if len(pending) == 32 or len(pending) + sum(len(x) for x in encoded) == end - first:
                    images = torch.from_numpy(np.stack(pending)).permute(0, 3, 1, 2).to(device)
                    encoded.append(encoder((images.float() / 255 - mean) / std).cpu())
                    pending.clear()
            features.append(torch.cat(encoded))
        data["vision"] = torch.cat(features, dim=-1)
        print(f"Cached episode {episode}: {end - first} frames per camera", flush=True)


def build_windows(episodes, stats, config, device, motion, trim_idle=False):
    conditions, actions, weights = [], [], []
    lead = ACTION_LEAD if motion else 0
    for episode, data in episodes.items():
        count = len(data[ACTION])
        state, target = (
            2 * (data[key] - stats[key]["min"]) / (stats[key]["max"] - stats[key]["min"] + 1e-8) - 1
            for key in (OBS_STATE, ACTION)
        )
        features = torch.cat([state, data["vision"]], dim=-1)
        anchors = torch.arange(count - config.horizon + config.n_obs_steps - lead)
        if trim_idle:
            local = (anchors[:, None] + torch.arange(-6, 21)).clamp(0, count - 1)
            changing = torch.zeros(len(anchors), dtype=torch.bool)
            for key, arm_threshold in ((OBS_STATE, 4), (ACTION, 5)):
                window = data[key][local].sort(dim=1).values
                spread = window[:, 23] - window[:, 3]
                changing |= (spread[:, :5].amax(dim=1) >= arm_threshold) | (spread[:, 5] >= 2)
            print(f"Episode {episode}: {int((~changing).sum())}/{len(anchors)} idle windows excluded", flush=True)
            anchors = anchors[changing]
        obs_indices = (anchors[:, None] + torch.tensor(config.observation_delta_indices)).clamp(min=0)
        target_frames = anchors[:, None] + torch.tensor(config.action_delta_indices)
        action_indices = (target_frames + lead).clamp(min=0)
        conditions.append(features[obs_indices].flatten(start_dim=1))
        chunk = target[action_indices]
        if trim_idle:
            chunk[..., -1] = target[(target_frames + GRIPPER_LEAD).clamp(min=0), -1]
        actions.append(chunk)
        future_motion = (state[anchors + lead + 6] - state[anchors]).abs().amax(dim=1)
        weights.append(1 + 4 * future_motion.clamp(max=1) if motion else torch.ones_like(future_motion))
    return (torch.cat(conditions).to(device), torch.cat(actions).to(device),
            torch.cat(weights).to(device))


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def checkpoint(directory, step, policy, optimizer, scheduler, processors):
    out = directory / "checkpoints" / f"{step:06d}"
    temporary = out.with_name(out.name + ".partial")
    temporary.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(temporary)
    for processor in processors:
        processor.save_pretrained(temporary)
    torch.save({"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
               temporary / "training_state.pt")
    temporary.rename(out)
    last = out.parent / ".last"
    last.symlink_to(out.name)
    last.replace(out.parent / "last")
    print(f"Saved {out}", flush=True)
    return out


def train(root, directory, steps, device, batch_size, motion=False, trim_idle=False,
          train_ids=None, eval_ids=EVAL_EPISODES):
    records = read_records(root)
    segments = MOTION_SEGMENTS if motion and train_ids is None else {}
    if train_ids is None:
        train_ids = tuple(segments) if segments else TRAIN_EPISODES
    if set(train_ids) & set(eval_ids) or (set(train_ids) | set(eval_ids)) - records.keys():
        raise ValueError("Training and evaluation episodes must exist and be disjoint.")
    episodes = {i: read_episode(root, records[i]) for i in train_ids}
    for i, (start, end) in segments.items():
        episodes[i] = {key: value[start:end] for key, value in episodes[i].items()}
    stats = train_statistics(episodes)
    config = DiffusionConfig(
        device=device, push_to_hub=False, n_obs_steps=2, horizon=16, n_action_steps=8,
        input_features={OBS_STATE: PolicyFeature(FeatureType.STATE, (6,)),
                        **{key: PolicyFeature(FeatureType.VISUAL, (3, 480, 640)) for key in CAMERAS}},
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (6,))},
        resize_shape=(96, 128), use_separate_rgb_encoder_per_camera=False,
        spatial_softmax_num_keypoints=8, down_dims=(32, 64), diffusion_step_embed_dim=32,
        noise_scheduler_type="DDIM", num_inference_steps=10,
    )
    policy = DiffusionPolicy(config).to(device)
    pre, post = make_pre_post_processors(config, dataset_stats=stats)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "run.json").write_text(json.dumps({
        "dataset": str(root), "train_episodes": train_ids, "held_out_episodes": eval_ids,
        "train_frames": sum(len(x[ACTION]) for x in episodes.values()),
        "excluded_episodes": sorted(records.keys() - set(train_ids) - set(eval_ids)),
        "motion_segments": segments, "action_lead_frames": ACTION_LEAD if motion else 0,
        "exclude_idle_windows": trim_idle, "gripper_lead_frames": GRIPPER_LEAD if trim_idle else None,
        "idle_rule": {"window_frames": 27, "arm_state_span": 4, "arm_target_span": 5,
                      "gripper_span": 2, "span_quantiles": [0.115, 0.885]} if trim_idle else None,
        "steps": steps, "batch_size": batch_size, "seed": SEED, "vision": "frozen pretrained ResNet-18 encoder",
        "target": "recorded 6D absolute leader target (action column)",
    }, indent=2) + "\n")
    cache_vision(root, records, episodes, policy, stats, device, segments)
    conditions, actions, weights = build_windows(episodes, stats, config, device, motion, trim_idle)
    training_summary = {
        "trainable_windows": len(conditions),
        "stationary_windows_removed": (
            sum(len(x[ACTION]) - config.horizon + config.n_obs_steps - ACTION_LEAD for x in episodes.values())
            - len(conditions) if trim_idle else 0
        ),
    }
    (directory / "windows.json").write_text(json.dumps(training_summary, indent=2) + "\n")
    if motion:
        draws = torch.multinomial(weights.cpu(), steps * batch_size, replacement=True)
        draws = draws.reshape(steps, batch_size).to(device)
    model = policy.diffusion
    model.unet.train()
    alpha = model.noise_scheduler.alphas_cumprod.to(device)
    optimizer = torch.optim.AdamW(model.unet.parameters(), lr=config.optimizer_lr, fused=device == "mps",
                                  betas=config.optimizer_betas, weight_decay=config.optimizer_weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (
        min((step + 1) / 500, 1) if step < 500 else
        0.5 * (1 + math.cos(math.pi * (step - 500) / max(steps - 500, 1)))
    ))
    losses = torch.zeros((), device=device)
    start = time.monotonic()
    log_every = min(250, steps)
    for step in range(1, steps + 1):
        indices = draws[step - 1] if motion else torch.randint(len(actions), (batch_size,), device=device)
        clean = actions[indices]
        noise = torch.randn_like(clean)
        t = torch.randint(len(alpha), (batch_size,), device=device)
        a = alpha[t, None, None]
        noisy = a.sqrt() * clean + (1 - a).sqrt() * noise
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model.unet(noisy, t, global_cond=conditions[indices]), noise)
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses += loss.detach()
        if step % log_every == 0:
            value = (losses / log_every).item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            losses.zero_()
            print(f"Step {step}/{steps} loss={value:.5f} steps/s={step / (time.monotonic() - start):.2f}", flush=True)
        if step in (1000, 10000, steps) or step % 20000 == 0:
            out = checkpoint(directory, step, policy, optimizer, scheduler, (pre, post))
            if step in (1000, steps):
                evaluate(root, out, directory / f"inference_{step:06d}.json", device,
                         lead=ACTION_LEAD if motion else 0, gripper_lead=GRIPPER_LEAD if trim_idle else None,
                         eval_ids=eval_ids)
    return out


@torch.inference_mode()
def evaluate(root, checkpoint_path, result_path, device, lead=0, gripper_lead=None, eval_ids=EVAL_EPISODES):
    policy = DiffusionPolicy.from_pretrained(checkpoint_path, local_files_only=True).to(device).eval()
    pre, post = make_pre_post_processors(
        policy.config, checkpoint_path,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    records = read_records(root)
    results = {}
    for episode in eval_ids:
        record = records[episode]
        joints = read_episode(root, record)
        anchors = torch.arange(1, len(joints[ACTION]) - policy.config.n_action_steps - lead + 1, 4)
        obs_indices = (anchors[:, None] + torch.tensor([-1, 0])).flatten()
        images = {}
        for camera in CAMERAS:
            unique, inverse = obs_indices.unique(sorted=True, return_inverse=True)
            frames = np.stack(list(copy_frame_arrays(root, record, camera, unique.tolist())))
            frames = torch.from_numpy(frames)[inverse].permute(0, 3, 1, 2)
            images[camera] = frames.reshape(-1, 2, 3, 480, 640)
        predicted = []
        latencies = []
        generator = torch.Generator().manual_seed(SEED + episode)
        for slice_start in range(0, len(anchors), 8):
            chunk = slice(slice_start, slice_start + 8)
            indices = anchors[chunk]
            batch = {k: v[chunk].float().div_(255) for k, v in images.items()}
            batch[OBS_STATE] = joints[OBS_STATE][indices[:, None] + torch.tensor([-1, 0])]
            processed = pre(batch)
            noise = torch.randn(len(indices), policy.config.horizon, 6, generator=generator)
            sync(device)
            start = time.monotonic()
            prediction = post(policy.predict_action_chunk(processed, noise=noise))
            sync(device)
            latencies.append((time.monotonic() - start) * 1000)
            predicted.append(prediction.cpu())
        actual = joints[ACTION][anchors[:, None] + lead + torch.arange(policy.config.n_action_steps)]
        if gripper_lead is not None:
            actual[..., -1] = joints[ACTION][anchors[:, None] + gripper_lead + torch.arange(policy.config.n_action_steps), -1]
        prediction = torch.cat(predicted)
        if prediction.shape != actual.shape or not prediction.isfinite().all():
            raise ValueError(f"Invalid policy predictions for episode {episode}")
        error = (prediction - actual).abs()
        baseline_error = (joints[OBS_STATE][anchors, None] - actual).abs()
        moving = baseline_error > 5
        results[episode] = {
            "num_windows": len(anchors), "output_shape": list(prediction.shape),
            "first_action_mae": error[:, 0].mean(dim=0).tolist(),
            "hold_current_position_first_action_mae": baseline_error[:, 0].mean(dim=0).tolist(),
            "chunk_mae": error.mean().item(), "hold_current_position_chunk_mae": baseline_error.mean().item(),
            "moving_joint_count": int(moving.sum()),
            "moving_joint_absolute_error_sum": error[moving].sum().item(),
            "moving_joint_baseline_error_sum": baseline_error[moving].sum().item(),
            "median_batch_inference_ms": float(np.median(latencies[1:])),
            "example_frame": anchors[0].item(), "example_prediction": prediction[0].tolist(),
            "example_label": actual[0].tolist(),
        }
    result_path.write_text(json.dumps({"checkpoint": str(checkpoint_path), "episodes": results}, indent=2) + "\n")
    print(f"Offline inference complete: {result_path}", flush=True)



@torch.inference_mode()
def live_inference(checkpoint_path, result_path, device):
    """Read the current cameras and follower encoders, then evaluate without sending commands."""
    from contextlib import ExitStack
    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    from capture_so101 import CALIBRATION, CAMERAS as camera_settings, PORT_IDS

    policy = DiffusionPolicy.from_pretrained(checkpoint_path, local_files_only=True).to(device).eval()
    pre, post = make_pre_post_processors(
        policy.config, checkpoint_path,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    serial = PORT_IDS["follower"]
    arm = SO101Follower(SO101FollowerConfig(
        port=f"/dev/cu.usbmodem{serial}", id=f"follower_{serial}", calibration_dir=CALIBRATION,
        use_degrees=False,
    ))
    names = [name.removesuffix(".pos") for name in arm.observation_features]
    cameras = {
        f"observation.images.{key}": OpenCVCamera(
            OpenCVCameraConfig(**{name: value for name, value in settings.items() if name != "type"})
        )
        for key, settings in camera_settings.items()
    }
    predictions = []
    with ExitStack() as stack:
        arm.bus.connect()
        stack.callback(arm.bus.disconnect, disable_torque=False)
        if not arm.bus.is_calibrated:
            raise RuntimeError("Follower calibration does not match the recording configuration.")
        for camera in cameras.values():
            camera.connect()
            stack.callback(camera.disconnect)
        previous = None
        for _ in range(21):
            start = time.monotonic()
            positions = arm.bus.sync_read("Present_Position", num_retry=2)
            observation = {OBS_STATE: torch.tensor([positions[name] for name in names])}
            for key, camera in cameras.items():
                rgb = camera.read_latest()
                observation[key] = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255
            if previous is not None:
                batch = {k: torch.stack((previous[k], v)).unsqueeze(0) for k, v in observation.items()}
                actions = post(policy.predict_action_chunk(pre(batch))).cpu()[0]
                if actions.shape != (policy.config.n_action_steps, 6) or not actions.isfinite().all():
                    raise ValueError("Invalid live prediction.")
                predictions.append({
                    "state": observation[OBS_STATE].tolist(), "target": actions[0].tolist(),
                    "e2e_ms": (time.monotonic() - start) * 1000,
                })
            previous = observation
            time.sleep(max(0.0, 1 / 30 - (time.monotonic() - start)))
    result_path.write_text(json.dumps({
        "checkpoint": str(checkpoint_path), "joint_names": names,
        "motor_commands_sent": 0, "predictions": predictions,
    }, indent=2) + "\n")
    print(f"Live read-only inference complete: {result_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holdout-every", type=int,
                        help="Hold out every Nth entire episode; train on the rest without legacy episode cuts")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--checkpoint", type=Path, help="Run offline inference only and write JSON to --output")
    parser.add_argument("--trim-idle", action="store_true", help="Drop stationary training windows and use a shorter lead for the gripper")
    parser.add_argument("--motion", action="store_true", help="Train on the reviewed motion segments with a short target lead")
    parser.add_argument("--live", action="store_true", help="Read live observations and print predictions without moving the arm")
    args = parser.parse_args()
    if args.trim_idle and not args.motion:
        parser.error("--trim-idle requires --motion")
    if args.live and not args.checkpoint:
        parser.error("--live requires --checkpoint")
    if not args.live and not args.dataset:
        parser.error("--dataset is required for training and offline evaluation")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    train_ids, eval_ids = None, EVAL_EPISODES
    if args.holdout_every is not None:
        if args.holdout_every < 2 or not args.dataset:
            parser.error("--holdout-every requires a dataset and a divisor of at least two")
        episodes = sorted(read_records(args.dataset))
        eval_ids = tuple(episodes[args.holdout_every - 1::args.holdout_every])
        train_ids = tuple(i for i in episodes if i not in eval_ids)
        if not eval_ids or not train_ids:
            parser.error("No training or evaluation episodes for that split")
    if args.live:
        live_inference(args.checkpoint.resolve(), args.output.resolve(), args.device)
    elif args.checkpoint:
        evaluate(args.dataset.resolve(), args.checkpoint.resolve(), args.output.resolve(), args.device, lead=ACTION_LEAD if args.motion else 0,
                 gripper_lead=GRIPPER_LEAD if args.trim_idle else None, eval_ids=eval_ids)
    else:
        train(args.dataset.resolve(), args.output.resolve(), args.steps, args.device,
              args.batch_size, args.motion, args.trim_idle, train_ids, eval_ids)


if __name__ == "__main__":
    main()
