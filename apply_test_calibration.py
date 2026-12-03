import argparse
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

from check_joint_motion import PORTS


# (homing offset, lower limit, upper limit) in encoder ticks.
# Only these joints were measured for the correction.
CALIBRATIONS = {
    'leader': {
        'shoulder_lift': ((1091, 3, 4083), (-1827, 859, 3235)),
        'elbow_flex': ((-1816, 7, 4079), (1178, 932, 3163)),
        'wrist_flex': ((881, 1, 4093), (1820, 864, 3231)),
    },
    'follower': {
        'shoulder_lift': ((-384, 1977, 2749), (186, 1413, 2681)),
        'elbow_flex': ((-2035, 836, 2244), (1206, 996, 3098)),
        'wrist_flex': ((1997, 250, 2512), (1108, 1068, 3026)),
    },
}


def stage_file(path, data, suffix):
    with NamedTemporaryFile(dir=path.parent, prefix=f'{path.stem}-', suffix=suffix, delete=False) as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
        return Path(file.name)


def apply_calibration(bus, path, original_file, original, updates):
    target = original | updates
    data = json.dumps({name: asdict(value) for name, value in target.items()}, indent=4)
    backup = stage_file(path, original_file, '.before-test.json')
    print(f'旧校准已备份到 {backup}', flush=True)
    staged = stage_file(path, (data + '\n').encode(), '.tmp')
    names = list(updates)
    try:
        if path.read_bytes() != original_file:
            raise RuntimeError('校准文件刚被修改，请重新检查。')

        try:
            # LeRobot unlocks the Feetech EEPROM when disabling torque.
            bus.disable_torque(names, num_retry=2)
            bus.write_calibration(updates, cache=False)
            if bus.read_calibration() != target:
                raise RuntimeError('舵机读回值与目标不一致。')
            if any(bus.sync_read('Torque_Enable', normalize=False, num_retry=2).values()):
                raise RuntimeError('舵机扭矩状态异常。')
            if path.read_bytes() != original_file:
                raise RuntimeError('校准文件在写入期间被修改。')
            staged.replace(path)
        except (Exception, KeyboardInterrupt) as error:
            try:
                bus.disable_torque(names, num_retry=2)
                bus.write_calibration({name: original[name] for name in names}, cache=False)
                if bus.read_calibration() != original:
                    raise RuntimeError('恢复后的舵机值与旧校准不一致。')
            except Exception as restore_error:
                raise RuntimeError(f'写入失败，回滚未验证。先不要启动跟随。备份 {backup}。{restore_error}') from error
            raise RuntimeError(f'写入失败，舵机已恢复到旧校准。{error}') from error
    finally:
        staged.unlink(missing_ok=True)
    print('写入成功，舵机读回与新文件一致，扭矩仍关闭。')


def main():
    parser = argparse.ArgumentParser(description='预览或写入实测得到的 SO-101 试运行校准。')
    parser.add_argument('arm', choices=CALIBRATIONS, help='leader 为主臂，follower 为从臂')
    parser.add_argument('--apply', action='store_true', help='备份、写入并核对舵机和本地校准')
    args = parser.parse_args()

    port = PORTS[args.arm]
    if args.arm == 'leader':
        arm = SO101Leader(SO101LeaderConfig(id='so101_leader', port=port))
    else:
        arm = SO101Follower(SO101FollowerConfig(id='so101_follower', port=port))

    path = arm.calibration_fpath
    bus = arm.bus
    try:
        original_file = path.read_bytes()
        bus.connect()
        if any(bus.sync_read('Torque_Enable', normalize=False, num_retry=2).values()):
            raise RuntimeError('有舵机扭矩开启。请退出控制程序后再试。')
        original = bus.read_calibration()
        if original != arm.calibration:
            raise RuntimeError('舵机里的校准与本地文件不一致。请先核对，避免覆盖现有设置。')

        updates = {}
        for name, (expected, target) in CALIBRATIONS[args.arm].items():
            value = original[name]
            current = (value.homing_offset, value.range_min, value.range_max)
            if current == target:
                print(f'{name} 已是目标校准 {target}')
                continue
            if current != expected:
                raise RuntimeError(f'{name} 当前校准 {current} 与测量时的 {expected} 不同。')
            offset, low, high = target
            updates[name] = replace(value, homing_offset=offset, range_min=low, range_max=high)
            print(f'{name}  偏移和限位 {current} → {target}')

        if args.apply and updates:
            apply_calibration(bus, path, original_file, original, updates)
        else:
            print('预览完成。' if updates else '目标校准已全部就绪。')
    except (OSError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == '__main__':
    main()
