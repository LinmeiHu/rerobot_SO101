"""本机 SO-101 双相机采集入口。用项目的 .venv/bin/python 运行。"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
CALIBRATION = BASE / "capture_calibration"
PORT_IDS = {"leader": "5CBC4312981", "follower": "5CBC4305191"}
CAMERAS = {
    name: dict(type="opencv", index_or_path=index, width=640, height=480, fps=30)
    for name, index in (("top", 0), ("wrist", 1))
}


def command(name, task, count, seconds, root, resume, follow_limit=5):
    limits = dict.fromkeys(("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "gripper"), float(follow_limit))
    limits["wrist_roll"] = 5.0
    args = [str(BASE / ".venv/bin/lerobot-record")]
    for role, serial in PORT_IDS.items():
        prefix = "robot" if role == "follower" else "teleop"
        args.extend([
            f"--{prefix}.type=so101_{role}",
            f"--{prefix}.port=/dev/cu.usbmodem{serial}",
            f"--{prefix}.id={role}_{serial}",
            f"--{prefix}.calibration_dir={CALIBRATION}",
            f"--{prefix}.use_degrees=false",
        ])
    return args + [
        "--robot.max_relative_target=" + json.dumps(limits), "--robot.cameras=" + json.dumps(CAMERAS),
        f"--dataset.repo_id=local/{name}", f"--dataset.root={root}",
        f"--dataset.single_task={task}", f"--dataset.num_episodes={count}",
        f"--dataset.episode_time_s={seconds}", "--dataset.reset_time_s=30",
        "--dataset.streaming_encoding=true", "--dataset.encoder_threads=2",
        "--dataset.fps=30", "--dataset.rgb_encoder.vcodec=h264",
        "--dataset.push_to_hub=false", "--dataset.no_stamp=true",
        f"--resume={str(resume).lower()}", "--play_sounds=false",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="数据集目录名，英文、数字、下划线或短横线")
    parser.add_argument("--task", required=True, help="每条示范的任务说明")
    parser.add_argument("--episodes", type=int, default=5, help="本次录制条数")
    parser.add_argument("--seconds", type=int, default=60, help="每条最长秒数")
    parser.add_argument("--resume", action="store_true", help="向已有数据集追加")
    parser.add_argument("--follow-limit", type=int, choices=(5, 10), default=5,
                        help="每轮目标与从臂实测位置的最大归一化差值；腕转固定为 5")
    opt = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", opt.name) or not opt.task.strip():
        parser.error("请填写有效的数据集名和任务。")
    if min(opt.episodes, opt.seconds) <= 0:
        parser.error("条数和时长必须为正数。")
    root = BASE / "datasets" / opt.name
    if root.exists() != opt.resume or (opt.resume and not (root / "meta/info.json").is_file()):
        parser.error("新建请使用未占用的名称；追加已有完整数据集请加 --resume。")
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
    for role, serial in PORT_IDS.items():
        cls, conf = ((SO101Leader, SO101LeaderConfig) if role == "leader"
                     else (SO101Follower, SO101FollowerConfig))
        arm = cls(conf(port=f"/dev/cu.usbmodem{serial}", id=f"{role}_{serial}", calibration_dir=CALIBRATION))
        arm.bus.connect()
        try:
            if not arm.bus.is_calibrated:
                sys.exit(f"{role} 的舵机校准与此套配置不符，请核对控制板和校准。")
        finally:
            arm.bus.disconnect(disable_torque=False)
    import cv2
    cameras = []
    try:
        for config in CAMERAS.values():
            cap = cv2.VideoCapture(config["index_or_path"], cv2.CAP_AVFOUNDATION)
            cameras.append(cap)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        previews = []
        for label, cap in zip(CAMERAS, cameras):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (480, 640):
                sys.exit(f"无法读取 {label} 的 640×480 画面，请检查 USB 和相机权限。")
            cv2.putText(frame, label, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            previews.append(cv2.resize(frame, (480, 360)))
        cv2.imshow("SO-101", cv2.hconcat(previews))
        print("请核对 top 为桌面、wrist 为夹爪，主从臂摆成相近姿势。在预览窗口按空格开始，其他键取消。", flush=True)
        if cv2.waitKey(0) != 32:
            return
    finally:
        for cap in cameras:
            cap.release()
        cv2.destroyAllWindows()
    args = command(opt.name, opt.task, opt.episodes, opt.seconds, root, opt.resume, opt.follow_limit)
    os.execv(args[0], args)


if __name__ == "__main__":
    main()
