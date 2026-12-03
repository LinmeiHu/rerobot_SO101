import argparse
from contextlib import ExitStack
from time import monotonic, sleep

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

from check_joint_motion import ENCODER_COUNTS, PORTS, encoder_delta


ARM_JOINTS = ('shoulder_lift', 'elbow_flex', 'wrist_flex')
REMAINING_JOINTS = ('shoulder_pan', 'wrist_roll', 'gripper')
JOINT_LABELS = {
    'shoulder_pan': '底座', 'shoulder_lift': '肩抬', 'elbow_flex': '肘弯',
    'wrist_flex': '腕弯', 'wrist_roll': '腕转', 'gripper': '夹爪',
}
TRAVEL = 34  # Approximately 3 degrees from the starting pose.
CONTROL_TRAVEL = 114  # Approximately 10 degrees from the starting pose.
WRIST_TRAVEL = 512  # Wrist roll moves at most 45 degrees from its starting pose.
STEP = 5
PERIOD = 0.1
DURATION = 10
REMAINING_DURATION = 20
GRIPPER_VOLTAGE_TIMEOUT = 0.5


def read(bus, joint, register):
    return bus.read(register, joint, normalize=False, num_retry=1)


def read_joints(bus, joints, register):
    return bus.sync_read(register, joints, normalize=False, num_retry=1)


def write(bus, joint, register, value):
    bus.write(register, joint, value, normalize=False, num_retry=1)


def check_status(bus, label, joints, *, allow_gripper_voltage=False):
    gripper_voltage_alarm = False
    for joint, status in read_joints(bus, joints, 'Status').items():
        if allow_gripper_voltage and joint == 'gripper' and status == 0x01:
            gripper_voltage_alarm = True
        elif status:
            raise RuntimeError(f'{label}{JOINT_LABELS[joint]}报告舵机告警 0x{status:02x}，跟随已停止。')
    return gripper_voltage_alarm


def can_hold_start(bus, joint, position):
    limits = bus.calibration[joint]
    if joint == 'wrist_roll' and not TRAVEL <= position < ENCODER_COUNTS - TRAVEL:
        return False
    return limits.range_min <= position <= limits.range_max


def require_safe_start(bus, label, joints, *, driving=False):
    if any(bus.sync_read('Torque_Enable', normalize=False, num_retry=1).values()):
        raise RuntimeError('有舵机已开启扭矩，请退出其他控制程序。')
    if not bus.is_calibrated or any(read_joints(bus, joints, 'Operating_Mode').values()):
        raise RuntimeError('当前校准或位置模式校验失败。')
    check_status(bus, label, joints)
    positions = read_joints(bus, joints, 'Present_Position')
    outside = []
    for joint, position in positions.items():
        limits = bus.calibration[joint]
        if not 0 <= limits.range_min < limits.range_max < ENCODER_COUNTS:
            raise RuntimeError(f'{label}{JOINT_LABELS[joint]}的单圈限位无效。')
        if not 0 <= position < ENCODER_COUNTS:
            raise RuntimeError(f'{label}{JOINT_LABELS[joint]}当前位置 {position} 超出单圈编码范围。')
        if driving and not can_hold_start(bus, joint, position):
            allowed = f'{TRAVEL}–{ENCODER_COUNTS - TRAVEL - 1}' if joint == 'wrist_roll' else f'{limits.range_min}–{limits.range_max}'
            outside.append(f'{JOINT_LABELS[joint]} {position}（可用 {allowed}）')
    if outside:
        raise RuntimeError(f'{label}以下关节需手动移回可用行程：{"、".join(outside)}。')
    return positions


def gripper_target(position, leader_start, follower_start, leader_limits, goal_limits):
    low, high = goal_limits
    minimum = leader_limits.range_min
    maximum = leader_limits.range_max
    position = max(minimum, min(maximum, position))
    anchor = max(minimum, min(maximum, leader_start))
    if position > anchor:
        return follower_start + round((high - follower_start) * (position - anchor) / (maximum - anchor))
    if position < anchor:
        return follower_start - round((follower_start - low) * (anchor - position) / (anchor - minimum))
    return follower_start


def full_range_speed(bus, joint):
    degrees_per_second = 24 if joint == 'gripper' else 14
    fine_speed_units = read(bus, joint, 'Phase') & 0x04
    rpm_per_unit = 0.0146 if fine_speed_units else 0.732
    return max(1, round(degrees_per_second / (rpm_per_unit * 6)))


def follow(leader, follower, leader_start, follower_start, *, travel=TRAVEL, duration=DURATION):
    joints = list(follower_start)
    goals = follower_start.copy()
    last_leader_positions = leader_start
    wrist_displacement = 0
    full_range = travel is None
    goal_limits = {}
    for joint, start in follower_start.items():
        limits = follower.calibration[joint]
        low = min(start, limits.range_min + TRAVEL)
        high = max(start, limits.range_max - TRAVEL)
        joint_travel = WRIST_TRAVEL if full_range and joint == 'wrist_roll' else travel
        if joint_travel is not None:
            low, high = max(start - joint_travel, low), min(start + joint_travel, high)
        goal_limits[joint] = low, high
    if 'gripper' in joints:
        leader_grip = leader.calibration['gripper']
        follower_grip = follower.calibration['gripper']
        gripper_scale = (follower_grip.range_max - follower_grip.range_min) / (
            leader_grip.range_max - leader_grip.range_min
        )
    peaks = {joint: [0, 0, 0] for joint in joints}
    limit_reported = set()
    gripper_alarm_since = None
    gripper_healthy_reads = 0
    end = monotonic() + duration if duration is not None else float('inf')
    print('跟随开始。缓慢移动主臂，按 Ctrl+C 停止。', flush=True)
    try:
        while monotonic() < end:
            gripper_alarm = check_status(leader, '主臂', joints, allow_gripper_voltage=full_range)
            check_status(follower, '从臂', joints)
            pause_gripper_now = False
            if gripper_alarm:
                now = monotonic()
                gripper_healthy_reads = 0
                if gripper_alarm_since is None:
                    print('主臂夹爪报告电压告警，暂停夹爪输入。', flush=True)
                    gripper_alarm_since = now
                    pause_gripper_now = True
                elif now - gripper_alarm_since >= GRIPPER_VOLTAGE_TIMEOUT:
                    raise RuntimeError('主臂夹爪电压告警 0x01 持续，跟随已停止。请检查主臂供电和夹爪三针线。')
            elif gripper_alarm_since is not None:
                gripper_healthy_reads += 1
                if gripper_healthy_reads >= 2:
                    print('主臂夹爪读数恢复，继续跟随。', flush=True)
                    gripper_alarm_since = None

            for joint, enabled in read_joints(follower, joints, 'Torque_Enable').items():
                if enabled != 1:
                    raise RuntimeError(f'从臂{JOINT_LABELS[joint]}扭矩意外关闭，跟随已停止。')
            leader_positions = read_joints(leader, joints, 'Present_Position')
            follower_positions = read_joints(follower, joints, 'Present_Position')
            next_goals = {}
            for joint in joints:
                low, high = goal_limits[joint]
                follower_position = follower_positions[joint]
                if not low - TRAVEL <= follower_position <= high + TRAVEL:
                    raise RuntimeError(
                        f'从臂{JOINT_LABELS[joint]}实际位置 {follower_position} 超出保护范围'
                        f'（当前目标 {goals[joint]}），跟随已停止。'
                    )
                peaks[joint][2] = max(peaks[joint][2], abs(follower_position - follower_start[joint]))
                if joint == 'gripper' and gripper_alarm_since is not None:
                    # Hold the actual aperture while the leader input is unreliable.
                    if pause_gripper_now:
                        next_goals[joint] = max(low, min(high, follower_position))
                    leader_positions[joint] = last_leader_positions[joint]
                    continue
                leader_position = leader_positions[joint]
                if not 0 <= leader_position < ENCODER_COUNTS:
                    raise RuntimeError(f'主臂{JOINT_LABELS[joint]}读数 {leader_position} 超出单圈编码范围。')
                previous_position = last_leader_positions[joint]
                displacement = leader_position - leader_start[joint]
                if joint == 'wrist_roll':
                    step = encoder_delta(leader_position, previous_position)
                    if abs(step) > ENCODER_COUNTS // 4:
                        raise RuntimeError(f'主臂腕转读数异常跳变 {previous_position} → {leader_position}，跟随已停止。')
                    wrist_displacement += step
                    displacement = wrist_displacement
                elif abs(leader_position - previous_position) >= ENCODER_COUNTS // 2:
                    raise RuntimeError(f'主臂{JOINT_LABELS[joint]}读数跳变 {previous_position} → {leader_position}，跟随已停止。')

                peaks[joint][0] = max(peaks[joint][0], abs(displacement))
                if joint == 'gripper' and full_range:
                    requested = gripper_target(
                        leader_position, leader_start[joint], follower_start[joint],
                        leader_grip, (low, high),
                    )
                else:
                    scaled = round(displacement * gripper_scale) if joint == 'gripper' else displacement
                    requested = follower_start[joint] + scaled
                target = max(low, min(high, requested))
                if target != requested and joint not in limit_reported:
                    print(f'{JOINT_LABELS[joint]}达到本次跟随范围，继续操作主臂或反向回到范围内。', flush=True)
                    limit_reported.add(joint)
                goal = goals[joint]
                max_step = (24 if joint == 'gripper' else 15) if full_range else STEP
                new_goal = goal + max(-max_step, min(max_step, target - goal))
                if new_goal != goal:
                    next_goals[joint] = new_goal

            for joint, goal in next_goals.items():
                write(follower, joint, 'Goal_Position', goal)
                goals[joint] = goal
                peaks[joint][1] = max(peaks[joint][1], abs(goal - follower_start[joint]))
            last_leader_positions = leader_positions
            sleep(PERIOD)
    except KeyboardInterrupt:
        pass  # The caller closes torque before displaying the summary.
    return peaks


def run_test(leader, follower, leader_start, follower_start, *, travel=TRAVEL, duration=DURATION):
    joints = list(follower_start)
    saved = {register: read_joints(follower, joints, register) for register in ('Goal_Speed', 'Torque_Limit')}
    try:
        for joint in joints:
            torque_limit = min(saved['Torque_Limit'][joint], 150 if joint == 'gripper' else 300)
            speed = full_range_speed(follower, joint) if travel is None else 8
            write(follower, joint, 'Goal_Speed', speed)
            write(follower, joint, 'Torque_Limit', torque_limit)
            if read(follower, joint, 'Torque_Enable'):
                raise RuntimeError('写入速度和扭矩限制后，舵机扭矩意外开启。')
            if read(follower, joint, 'Goal_Speed') != speed or read(follower, joint, 'Torque_Limit') != torque_limit:
                raise RuntimeError('无法确认舵机已进入低速、限扭矩设置。')

        for joint in joints:
            start = read(follower, joint, 'Present_Position')
            if not can_hold_start(follower, joint, start):
                raise RuntimeError(f'从臂{JOINT_LABELS[joint]}已移出可用行程，请摆回再试。')
            follower_start[joint] = start
            write(follower, joint, 'Goal_Position', start)
            if read(follower, joint, 'Goal_Position') != start:
                raise RuntimeError('从臂目标位置读回不一致，测试已停止。')
            if read(follower, joint, 'Status') or abs(read(follower, joint, 'Present_Position') - start) > STEP:
                raise RuntimeError('从臂启动前状态改变，测试已停止。')
            if read(follower, joint, 'Torque_Enable') == 0:
                write(follower, joint, 'Torque_Enable', 1)
            if read(follower, joint, 'Torque_Enable') != 1:
                raise RuntimeError('没有确认从臂舵机进入驱动状态。')
        peaks = follow(leader, follower, leader_start, follower_start, travel=travel, duration=duration)
    finally:
        for joint in joints:
            try:
                write(follower, joint, 'Torque_Enable', 0)
            except (OSError, RuntimeError):
                continue  # Try the other joints before verifying the stop.
        try:
            if any(read_joints(follower, joints, 'Torque_Enable').values()):
                raise RuntimeError('扭矩还处于开启状态。')
        except (OSError, RuntimeError) as error:
            raise RuntimeError('无法确认测试关节扭矩关闭，请托住从臂并立即切断从臂电源。') from error
        print('从臂测试关节扭矩已关闭。', flush=True)
        for register, values in saved.items():
            for joint, value in values.items():
                write(follower, joint, register, value)
    for joint, (input_peak, command_peak, actual_peak) in peaks.items():
        print(
            f'{JOINT_LABELS[joint]}：主臂最大移动 {input_peak * 360 / ENCODER_COUNTS:.1f}°，'
            f'发往从臂的最大目标变化 {command_peak * 360 / ENCODER_COUNTS:.1f}°，'
            f'从臂最大实测移动 {actual_peak * 360 / ENCODER_COUNTS:.1f}°。'
        )


def main():
    parser = argparse.ArgumentParser(description='SO-101 小幅跟随测试。')
    parser.add_argument('--run', action='store_true', help='启动跟随，默认只读')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--three-joints', action='store_true', help='测试肩抬、肘弯、腕弯')
    mode.add_argument('--shoulder', action='store_true', help='只测试肩抬，默认只测试肘弯')
    mode.add_argument('--control', action='store_true', help='连续控制肩抬、肘弯、腕弯，按 Ctrl+C 停止')
    mode.add_argument('--remaining-joints', action='store_true', help='用 20 秒测试底座、腕转和夹爪')
    mode.add_argument('--all-joints', action='store_true', help='连续六轴跟随，按 Ctrl+C 停止')
    args = parser.parse_args()
    if args.all_joints:
        joints = list(JOINT_LABELS)
    elif args.three_joints or args.control:
        joints = list(ARM_JOINTS)
    elif args.remaining_joints:
        joints = list(REMAINING_JOINTS)
    elif args.shoulder:
        joints = ['shoulder_lift']
    else:
        joints = ['elbow_flex']
    labels = '、'.join(JOINT_LABELS[joint] for joint in joints)
    continuous = args.control or args.all_joints
    leader = SO101Leader(SO101LeaderConfig(id='so101_leader', port=PORTS['leader'])).bus
    follower = SO101Follower(SO101FollowerConfig(id='so101_follower', port=PORTS['follower'])).bus

    try:
        if args.run:
            if 'gripper' in joints:
                print('夹爪留空、略微张开，手腕离开机械限位。')
            input(f'跟随关节：{labels}。清空从臂周围，托稳前臂并避开夹缝。准备好后按回车。')
        with ExitStack() as stack:
            for bus in (leader, follower):
                bus.connect()
                stack.callback(bus.disconnect, disable_torque=False)
            leader_start = require_safe_start(leader, '主臂', joints)
            follower_start = require_safe_start(follower, '从臂', joints, driving=True)
            for joint in joints:
                print(f'{JOINT_LABELS[joint]} 检查时位置：主臂 {leader_start[joint]}，从臂 {follower_start[joint]}。')
            if args.run:
                travel = CONTROL_TRAVEL if continuous else TRAVEL
                if args.all_joints:
                    travel = None
                duration = REMAINING_DURATION if args.remaining_joints else DURATION
                if continuous:
                    duration = None
                run_test(leader, follower, leader_start, follower_start, travel=travel, duration=duration)
            else:
                print('只读检查通过。')
    except KeyboardInterrupt:
        print('\n测试已手动结束。')
    except (OSError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
