# SO-101 双相机抓取：从装机到实机投放

用 LeRobot SO-101 主臂示教，让从臂把桌垫上的紫色方块放进黑色笔筒。仓库包含三套完整的 LeRobot 数据集、训练与控制代码、最终 100,000 步权重和四次实机尝试的双相机记录。克隆后可以直接做离线推理，无需连接机械臂。

**实机结果**：从折回的高位起步，采用新数据训练的 Diffusion Policy、成功示范轨迹引导和腕部视觉检查，约 16.5 秒确认夹住方块，23.3 秒完成投放，结束时确认扭矩关闭。纯策略曾从起点运行约 2.2 秒，在接近阶段触发关节范围保护。一次完整的引导抓取能验证流程跑通，纯策略的独立抓取成功率仍待测量。[完整执行记录](evidence/rollout_04/receipt.json)

| 腕部相机：搬运中的方块 | 顶部相机：投放后的笔筒 |
| --- | --- |
| ![方块夹在两爪之间](evidence/rollout_04/0080_wrist.jpg) | ![方块已进入黑色笔筒](evidence/rollout_04/0089_top.jpg) |

## 参考教程与对应步骤

| 做到哪一步 | 教程里重点看什么 | 本项目如何使用 |
| --- | --- | --- |
| 装机、认串口、校准 | 按关节核对主臂舵机型号，逐个设置电机 ID，再做零位和行程校准。[LeRobot 官方 SO-101 装配教程](https://huggingface.co/docs/lerobot/so101) | 第 1、2 节给出本机的端口和校准目录。换一套机械臂时重新测量零位和行程。 |
| 接顶部和腕部相机 | 枚举 OpenCV 设备，查看各设备的画面，再填写索引、分辨率和帧率。[LeRobot 官方相机教程](https://huggingface.co/docs/lerobot/cameras) | 第 3 节在录制前并排显示两幅图，按桌面和夹爪的实际视角确认各自的名称。 |
| 主从示教与数据采集 | 从遥操作开始，逐条录制、复位和检查示范，再训练与评估策略。[LeRobot 官方实机模仿学习教程](https://huggingface.co/docs/lerobot/il_robots) | 第 3、4 节给出本地采集和处理方式。Clean50 按整条示范划分训练集与留出集。 |
| 理解动作块与滚动推理 | 给定视觉观测预测一段动作，执行其中一部分，再根据新观测预测下一段。[Diffusion Policy 原论文与作者演示](https://diffusion-policy.cs.columbia.edu/) | 第 5、6 节给出本项目的两帧输入、六维关节目标和动作块参数。异步融合、示范引导和腕部闭爪检查见仓库控制代码。 |

## 1. 装机与环境

1. 固定主、从臂底座，按套件对应的 SO-101 装配图核对舵机型号、主臂各轴减速比和舵盘方向。新舵机先单个接控制板，按工具提示设置 ID 和波特率，再按底座、肩、肘、腕弯、腕转、夹爪的次序串接。已配置的整机可直接识别端口。按舵机与控制板标称电压供电，断电后调整舵机线。[官方 SO-101 装配图、接线与分轴视频](https://huggingface.co/docs/lerobot/so101)
2. 顶部相机固定在立柱上，能看到方块、笔筒和整个操作区。腕部相机固定在夹爪附近，张爪时两爪之间应可见。给腕线留出转动余量。相机位置、画面方向和桌垫位置决定实机图像能否和示范对应。
3. 本项目在 Apple Silicon、Python 3.12、LeRobot 0.7.0、PyTorch 2.15.0 和 MPS 上运行。以下命令均从仓库根目录执行。采集入口使用 macOS AVFoundation，并从项目内的虚拟环境启动录制器；实机执行入口使用 MPS。

```bash
git clone https://github.com/LinmeiHu/rerobot_SO101.git
cd rerobot_SO101
brew install uv ffmpeg
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements-macos.txt
lerobot-find-port
lerobot-find-cameras opencv
```

分别标记主臂和从臂的串口。在 [capture_so101.py](capture_so101.py) 核对 `PORT_IDS` 与 `CAMERAS`。本机主臂序列号为 `5CBC4312981`，从臂为 `5CBC4305191`，外接顶部相机为 0、腕部为 1。重新插拔后索引可能变化。macOS 相机授权也涵盖 USB 相机，授权后仍须在采集预览核对实际画面。

## 2. 校准与首次跟随

新套件先按官方装配流程完成电机配置。下面的变量对应本机，换设备时替换为刚识别的序列号。两个校准文件的 ID、目录必须与录制器一致。

```bash
LEADER=5CBC4312981
FOLLOWER=5CBC4305191
# 仅在新舵机尚未配置时，按交互提示逐个接线
lerobot-setup-motors --teleop.type=so101_leader --teleop.port="/dev/cu.usbmodem$LEADER"
lerobot-setup-motors --robot.type=so101_follower --robot.port="/dev/cu.usbmodem$FOLLOWER"
```

```bash
lerobot-calibrate --teleop.type=so101_leader --teleop.port="/dev/cu.usbmodem$LEADER" \
  --teleop.id="leader_$LEADER" --teleop.calibration_dir="$PWD/capture_calibration"
lerobot-calibrate --robot.type=so101_follower --robot.port="/dev/cu.usbmodem$FOLLOWER" \
  --robot.id="follower_$FOLLOWER" --robot.calibration_dir="$PWD/capture_calibration"
```

按交互提示摆中位，然后缓慢扫过各轴实际可用行程。留意肘部编码器过零、腕转绕线和夹爪端点。仓库的 [校准文件](capture_calibration/) 对应这对控制板及其装配零位。更换舵机、重装舵盘或交换控制板后要重新实测。采集程序会比较舵机与文件中的校准值。

早期调试工具也保留在仓库中：`check_joint_motion.py` 只读测行程，`test_elbow_follow.py` 默认只读，添加 `--run` 才会驱动从臂。**这两个工具沿用早期控制板端口和设备 ID**，使用前核对 `check_joint_motion.PORTS` 以及跟随脚本中的 ID 和校准目录。`apply_test_calibration.py` 保存了早期设备三个关节的实测修正，`--apply` 会写舵机；新设备使用上面的交互校准。首次跟随先留空夹爪、使两臂姿态相近，小幅移动主臂，逐轴确认方向与响应，再开始整段示教。

## 3. 收集一条可用的示范

```bash
python capture_so101.py --name my_pick_place --task '把紫色方块抓起并放入黑色笔筒' \
  --episodes 10 --seconds 60 --follow-limit 10
```

1. 摆好方块和笔筒，主从臂放在相近起姿。预览左侧应看到桌面全景，右侧应看到夹爪。预览窗口按空格开始，其他键取消。
2. 完整做一遍接近、张爪、对准、闭爪、抬升、搬运、松爪。腕部画面应能判断方块何时进入两爪之间，顶部画面应能判断是否落入笔筒。
3. 成功后按右方向键提前结束当前段，进入复位阶段。左方向键重录当前条，Esc 结束采集。等待录制器写完文件再退出。同名数据集继续录制时加 `--resume`，`--episodes` 指本次追加条数。
4. 每条复位时小幅改变初始位置；录制失败、抓空、手挡住关键画面的条目可当场重录。抓稳和松爪需要的短暂停顿应保留，末尾无动作的长等待可提前结束。观察跟随滞后时先检查校准、舵机告警、USB 和控制频率。`--follow-limit` 为每轮相对从臂实测值的最大归一化位移，默认 5，本次使用过 10，腕转始终限 5。调大允许步幅也会增大单次运动量。

## 4. 数据组织与清理

| 目录 | 示范条数 | 帧数 | 用途 |
| --- | ---: | ---: | --- |
| [block_to_cup](datasets/block_to_cup/) | 3 | 2,673 | 早期试录 |
| [block_to_cup_follow10](datasets/block_to_cup_follow10/) | 10 | 9,445 | 跟随限幅 10 的示范；其中编号 9 提供实机引导轨迹 |
| [so101_pick_place_top_wrist_clean50](datasets/so101_pick_place_top_wrist_clean50/) | 50 | 18,221 | 最终训练与留出评估 |

各目录的 `meta/` 描述 episode、任务与特征，`data/` 保存时间、从臂实测状态和主臂目标，`videos/` 保存顶部与腕部两路 640×480、30 FPS 视频。同一 MP4 可以包含多条示范，应按 episode 元数据的起止时间取帧。六维顺序为底座、肩抬、肘弯、腕弯、腕转、夹爪；数值采用 LeRobot 校准后的归一化位置。

Clean50 的上游清理从 21,256 帧中裁去 3,035 个末尾停顿帧。项目复核了两路视频各 18,221 帧与关节记录的对应关系，然后按整条示范划分 40 条训练、10 条留出。训练中再排除 1,368 个持续静止窗口，保留 12,286 个训练窗口。归一化统计只从训练集计算。换数据时应先核对相机命名、关节顺序、时间戳、动作和图像对齐，再看闭爪及释放前后的连续画面。[上游逐条清理记录](datasets/so101_pick_place_top_wrist_clean50/cleaning.json) · [数据质检](evidence/clean50_data_qc.json) · [训练配置](models/clean50/run.json)

## 5. 训练 100,000 步

```bash
DATA=datasets/so101_pick_place_top_wrist_clean50
python train_so101_diffusion.py --dataset "$DATA" --output outputs/my_clean50_100k \
  --steps 100000 --batch-size 16 --holdout-every 5 --motion --trim-idle --device mps
```

每次输入最近两个时刻的顶部图、腕部图及六维关节状态。两路图像共享冻结的预训练 ResNet-18，视觉特征缓存在内存中；时序 U-Net 学习六维绝对关节目标。预测时域 16 帧，返回 8 步动作块，DDIM 采样 10 步。手臂目标前移 9 帧，夹爪目标前移 2 帧。较短的夹爪提前量保留了观察对准后闭爪的时序。首次训练须能获得 ResNet-18 预训练权重。训练输出目录使用新的名称，脚本会定期写检查点、训练配置和评估结果。

## 6. 离线推理、相机只读推理与实机执行

以下命令使用仓库随附的最终权重。处理器 JSON 及其归一化权重也在同一目录，复制模型时应一并保留。

```bash
DATA=datasets/so101_pick_place_top_wrist_clean50
CKPT=models/clean50/checkpoints/100000
mkdir -p outputs
python train_so101_diffusion.py --dataset "$DATA" --checkpoint "$CKPT" --device mps \
  --holdout-every 5 --motion --trim-idle --output outputs/offline.json
python train_so101_diffusion.py --live --checkpoint "$CKPT" --device mps --output outputs/live.json
```

第一条推理命令可离开硬件运行。第二条需要从臂和双相机，只读真实观测。相同 10 条留出示范的 872 个窗口上，8 步关节目标平均绝对误差约为 5.55，保持当前位置的基线约为 6.06，上一版模型约为 19.68。单位为归一化关节位置；夹爪能否抓住物体还要看实机接触和释放。[最终模型评估](evidence/inference_100000.json) · [旧模型同集对照](evidence/previous_model_on_same_holdout.json) · [实机只读推理](evidence/inference_live_100000.json)

**复现已成功的引导抓取**：按起始图摆好桌垫、方块、笔筒和高位折回的从臂。腕部 HSV 检测与夹爪开度阈值针对本机紫色方块、光照和相机安装位置。改变物体尺寸、颜色、镜头或笔筒位置后，需要重新检查抓取与释放位置。[起始姿势](evidence/guided_start_top.jpg)

```bash
python rollout_so101_diffusion.py --checkpoint "$CKPT" --workspace-dataset "$DATA" \
  --guided --guided-entry --seconds 35 --output outputs/preflight_01

# 上一步显示 ready 后，清空运动范围，人在电源旁，使用一个新的输出目录
python rollout_so101_diffusion.py --checkpoint "$CKPT" --workspace-dataset "$DATA" \
  --guided --guided-entry --seconds 35 --output outputs/grasp_01 --execute
```

执行时只驱动从臂。异步推理将重叠动作块按观测帧对齐并融合；引导轨迹规定接近和搬运路径，模型做有限修正。下降时等待腕部和开度跟上，腕部图像确认方块进入夹爪后才闭爪。控制器同时检查舵机状态、目标步幅、跟踪误差及示范覆盖范围。正常结束后读回扭矩状态。每次输出目录保存 `receipt.json` 和两个视角的抽样图像。

需要停止时按 Ctrl+C，或在另一终端执行 `touch outputs/grasp_01/STOP`。如有碰撞风险或程序失去响应，直接切断从臂电源。复位前确认扭矩已关闭。起始姿势检查失败时先对照起始图和日志中的实测关节值，避免通过扩大限幅强行起步。

## 7. 从抓空到投放的调试记录

| 运行 | 观察 | 对控制的启示 |
| --- | --- | --- |
| [01：对准后续抓](evidence/rollout_01/receipt.json) | 人工对准后从抓取位开始，引导模式完成夹取和投放 | 分开检查接触、搬运和释放，先确认夹持阶段可行 |
| [02：纯策略从起点出发](evidence/rollout_02/receipt.json) | 约 2.2 秒后目标超出示范覆盖范围；腕部滞后，夹爪尚未充分张开 | 同时查看模型目标、限幅后的指令和实测值；只看模型推理速度解释不了这次停机 |
| [03：复位检查](evidence/rollout_03/receipt.json) | 起姿与示范起点偏差过大，零条控制指令 | 单看桌面画面很难判断腕弯角度，应一起核对关节状态 |
| [04：从高位完整抓取](evidence/rollout_04/receipt.json) | 从示范覆盖的折回姿势接入路径，方块最终落入笔筒 | 保留关节限幅，将目标约束到可达示范范围，并等待实际张爪与腕部到位 |

迁移到新桌面时，可按同一顺序排查：先看双视角与示范是否一致，再查起姿和目标跟踪，最后看闭爪时的腕部图像与持续开度，以及松爪后的杯内画面。

## 8. 解决过的问题与验证方法

| 遇到的问题 | 采取的措施 | 如何核对结果 |
| --- | --- | --- |
| 早期肩、肘、腕的校准行程需要修正 | 断开跟随，手动扫过关节行程，用只读工具看编码器过零与肘部中点。按该臂的实测值修正，再做小幅跟随。 | 修正脚本保留了三个关节修正前后的数值，并在写入时读回核对。复用工具时先确认控制板身份。[行程测量](check_joint_motion.py) · [校准修正](apply_test_calibration.py) |
| macOS 授权后仍需分清外接相机与内置相机 | 给两路外接相机固定名称，开始采集前读取实际图像，检查分辨率并显示双路预览。 | 顶部能看见方块与杯口，腕部能看见两爪。Clean50 中两个视角各解码出 18,221 帧，与关节记录数一致。[采集入口](capture_so101.py) · [质检记录](evidence/clean50_data_qc.json) |
| 末尾等待和持续静止占用训练窗口 | 上游按条裁掉末尾长停顿；训练脚本在训练集内剔除持续静止窗口，同时为手臂和夹爪设置不同的目标提前量。 | 逐条裁剪共移除 3,035 帧；训练阶段另排除 1,368 个窗口，保留 12,286 个。可分别核对两个阶段，避免把帧数与窗口数相加。[裁剪记录](datasets/so101_pick_place_top_wrist_clean50/cleaning.json) · [窗口统计](models/clean50/windows.json) |
| 相邻动作块切换时，旧预测和新预测可能对应不同的控制时刻 | 后台推理，以观测帧号对齐两个动作块，对重叠部分做三帧融合。当前动作块过期时停止执行。 | 运行记录的 `chunk_frame` 和 `inference_ms` 可用于检查切换时机。尚未做同条件的抖动幅度对照实验。[调度实现](so101_action_chunks.py) · [执行记录](evidence/rollout_04/receipt.json) |
| 从起点出发时腕部滞后、夹爪开度不足，方块仍在爪侧 | 保留步幅和跟踪限幅，从已验证的高位接入示范轨迹；下降时等关节与夹爪跟上，闭爪前检查腕部图像，确认夹持后才抬升。 | 第 02 次在接近阶段保护停机；第 04 次约 16.5 秒确认夹持，23.3 秒完成投放。实机验证覆盖这套摆位下的引导抓取，纯策略和改变摆位后的成功率仍待测量。[停机时的腕部图](evidence/rollout_02/0009_wrist.jpg) · [搬运](evidence/rollout_04/0080_wrist.jpg) · [投放结果](evidence/rollout_04/0089_top.jpg) |
