import argparse
from collections import Counter
from time import monotonic, sleep

from rustypot import Bus, find_model


PORTS = {
    'leader': '/dev/cu.usbmodem5A7A0577491',
    'follower': '/dev/cu.usbmodem5A680109881',
}
JOINTS = ('底座', '肩抬', '肘弯', '腕弯', '腕转', '夹爪')
SERVO_IDS = range(1, len(JOINTS) + 1)
ENCODER_COUNTS = 4096
SAMPLE_SECONDS = 60
ELBOW_INDEX = JOINTS.index('肘弯')
ELBOW_ID = SERVO_IDS[ELBOW_INDEX]


def encoder_delta(current, previous):
    half_turn = ENCODER_COUNTS // 2
    return (current - previous + half_turn) % ENCODER_COUNTS - half_turn


def sample(bus):
    previous = bus.sync_read_register(list(SERVO_IDS), 'present_position', retries=2)
    lows = previous.copy()
    highs = previous.copy()
    continuous = previous.copy()
    continuous_lows = previous.copy()
    continuous_highs = previous.copy()
    jumps = Counter()
    alarms = Counter()
    errors = Counter()
    frames = 1
    deadline = monotonic() + SAMPLE_SECONDS

    try:
        while monotonic() < deadline:
            try:
                values = bus.sync_read_register_with_error(list(SERVO_IDS), 'present_position')
            except (OSError, RuntimeError) as error:
                if str(error).endswith(('Broken pipe', 'No such device or address', 'Device not configured')):
                    raise ConnectionError(f'USB 串口已中断，本轮采样无效。重新连接 USB 后再运行。({error})') from error
                errors[str(error)] += 1
            else:
                for index, (position, status) in enumerate(values):
                    continuous[index] += encoder_delta(position, previous[index])
                    continuous_lows[index] = min(continuous_lows[index], continuous[index])
                    continuous_highs[index] = max(continuous_highs[index], continuous[index])
                    lows[index] = min(lows[index], position)
                    highs[index] = max(highs[index], position)
                    if abs(position - previous[index]) > ENCODER_COUNTS // 2:
                        if not jumps[index]:
                            print(f'{JOINTS[index]}读数跳变 {previous[index]} → {position}', flush=True)
                        jumps[index] += 1
                    if status:
                        alarms[(JOINTS[index], f'0x{status:02x}')] += 1
                    previous[index] = position
                frames += 1
            sleep(0.020)
    except KeyboardInterrupt:
        print('\n采样提前结束。')

    print(f'成功读取 {frames} 帧，通讯错误 {sum(errors.values())} 次，舵机告警 {sum(alarms.values())} 次。')
    for index, joint in enumerate(JOINTS):
        low = continuous_lows[index]
        high = continuous_highs[index]
        span = high - low
        center = round((low + high) / 2) % ENCODER_COUNTS if 0 < span < ENCODER_COUNTS else '—'
        print(
            f'{joint}  MIN={lows[index]}  MAX={highs[index]}  跳变={jumps[index]}  '
            f'连续端点={low}…{high}  行程={span}  中点={center}'
        )
    if errors:
        print(f'通讯错误 {dict(errors)}')
    if alarms:
        print(f'舵机告警 {dict(alarms)}')
    elbow_low = continuous_lows[ELBOW_INDEX]
    elbow_high = continuous_highs[ELBOW_INDEX]
    if errors or not 0 < elbow_high - elbow_low < ENCODER_COUNTS:
        return None
    return round((elbow_low + elbow_high) / 2) % ENCODER_COUNTS


def show_elbow_center(bus, target):
    print(f'肘弯实测行程的中点读数为 {target}。')
    print('缓慢移动肘关节，让偏差接近 0。保持姿势，按 Ctrl+C 退出。', flush=True)
    deadline = monotonic() + SAMPLE_SECONDS
    try:
        while monotonic() < deadline:
            position = bus.read_register(ELBOW_ID, 'present_position', retries=2)
            difference = encoder_delta(position, target)
            degrees = difference * 360 / ENCODER_COUNTS
            print(f'\r肘弯 {position:4d} / 中点 {target:4d} / 偏差 {degrees:+7.1f}°', end='', flush=True)
            sleep(0.150)
    except KeyboardInterrupt:
        pass
    finally:
        print()


def main():
    parser = argparse.ArgumentParser(description='只读检查 SO-101 手动关节行程。')
    parser.add_argument('arm', choices=PORTS, help='leader 为主臂，follower 为从臂')
    elbow_mode = parser.add_mutually_exclusive_group()
    elbow_mode.add_argument('--center-elbow', action='store_true', help='扫过肘关节两端后，显示距中点的实时偏差')
    elbow_mode.add_argument('--elbow-target', type=int, metavar='POSITION', help='使用已测中点，直接显示实时偏差')
    args = parser.parse_args()
    if args.elbow_target is not None and not 0 <= args.elbow_target < ENCODER_COUNTS:
        parser.error('--elbow-target 必须在 0 到 4095 之间。')

    port = PORTS[args.arm]
    _, definition = find_model('sts3215')
    try:
        if args.elbow_target is None:
            input('准备好后按回车开始，采样 60 秒，Ctrl+C 可提前结束。')
        with Bus(port, 1_000_000, 0.050, dict.fromkeys(SERVO_IDS, definition)) as bus:
            torque = bus.sync_read_register(list(SERVO_IDS), 'torque_enable', retries=2)
            if any(torque):
                parser.exit(1, '有舵机扭矩开启，检查已停止。请退出控制程序后再测。\n')
            if args.elbow_target is not None:
                show_elbow_center(bus, args.elbow_target)
                return
            if args.center_elbow:
                print('采样开始。托住机械臂，只把肘关节缓慢走到两端，走完按 Ctrl+C。', flush=True)
            else:
                print('采样开始。托住机械臂，缓慢活动肩抬、肘弯、腕弯。', flush=True)
            elbow_center = sample(bus)
            if args.center_elbow:
                if elbow_center is None:
                    parser.exit(1, '未获得可用的肘弯行程。请检查通讯并重新手动走过两端。\n')
                show_elbow_center(bus, elbow_center)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f'读取失败 {port} {error}\n')


if __name__ == '__main__':
    main()
