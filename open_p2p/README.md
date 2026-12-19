# OpenP2P 训练与评测

从项目根目录运行。训练和正式评测代码由本仓库维护，依赖与权重按项目目录布局读取。

## 当前工作流与训练约束

Run from the workspace root. Use models/va_v0.2 for single goals and models/va_v0.3 for ordered goals. Use tools/test_va/test_va.cmd for Windows validation.

- 扩充数据时整局标注，先按比赛划分数据集，保留原始证据与其他任务。测试片段进入纠错训练后记录来源，不能再作为独立测试。
- 任务特定的标签、损失、蒸馏和采样策略限于训练阶段。部署时由模型决定动作、等待和结束。新增网络能力需说明跨任务用途并检查既有能力回归。不得用执行器中的任务规则代替学习。
- 保留基线与对照，记录训练参数、随机种子、数据版本、权重摘要和失败样本。固定录像、模拟设备和真机结果分别报告。真机以实际结果验收。
- 部署同协议模型只同步模型包。启动器在加载时计算权重摘要，无需按版本修改代码。

## 历史开环基线

| 操作 | 命令 |
|---|---|
| 离线评测购买动作 | `python repo/open_p2p/evaluate_goal.py` |
| 训练并导出购买模型 | `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python repo/open_p2p/chunk_more.py`（Linux） |
| 准备多商品示范 | `python repo/open_p2p/prepare_basket.py` |
| 训练 e1 并导出 | `python repo/open_p2p/train_basket.py` |
| 离线评测 e1 | `python repo/open_p2p/evaluate_basket.py` |

e1 使用冻结的 v0.1 权重和 20 局示范。数据划分依赖两批 rows.json 和 pilot20/resume20_audit.json。训练会覆盖 models/va_e1/policy.pt，发布时记录权重摘要。离线区域仅用于评测，结果分别统计录像原始目标和重组指令。

离线评测默认读取 `models/va_v0.1/` 和 `others/temp/va_v1/` 的留出录像样本，无需游戏窗口。输出每段事件、顺序正确数和顺序正确样本的取整坐标误差。仅用于回放评估，不代表实机成功率。

训练会重写部署权重。运行前确认 `others/temp/va_v1/best.pt`、两批预处理样本（va_v1、va_more）、`tools/annotation/` 和 `tools/open_p2p/` 中的运行依赖完整。单次对比脚本在 `others/temp/open_p2p/`。

## Historical training recipes

Run the following Windows commands from the sibling FramePilot checkout (repo/).

| Stage | Entry points |
|---|---|
| Capture | `..\tools\static_target\collect_static_target.py` records frames, video and input streams; `src\yolo_rule_teacher.py` is the practice-range demonstration policy. |
| Convert and label | `..\tools\static_target\annotate_clean.py` and `link_shot_evidence.py` process **already reviewed** episodes; `export_range_video.py` exports a saved-frame session to MP4. |
| Train | `open_p2p\prepare_training_windows.py` aligns the selected sessions. `train_p2p_pretrained_bc.py` fine-tunes the official Open-P2P-150M weights. |
| Evaluate | `open_p2p\evaluate_p2p_pretrained_bc.py` replays saved data without opening a device. `open_p2p\run_visual_range.py --observe` runs live prediction without sending input. |

The Windows workspace keeps `data`, `models`, `tools` and the GPU Python
environment (`.venv-gamescaling`) beside the checkout. The collector uses the
client environment; the teacher and training/evaluation use the GPU environment.
For Open-P2P, provision the [upstream source](https://github.com/elefant-ai/open-p2p)
at `..\tools\open_p2p\vendor\open-p2p`, its Python dependencies and CUDA-enabled
PyTorch, and the official checkpoint at
`..\models\Open-P2P-150M\weights\150M\checkpoint-step=00500000.ckpt`.
Weights, datasets, third-party SDKs and run outputs are not versioned here.

Example for the single-target BC experiment (PowerShell; use fresh output directories):

```powershell
$python = '..\.venv-gamescaling\Scripts\python.exe'
$data = '..\data\20261128_static_target'
$work = '..\others\temp\experiments\open_p2p'
$train = @(1..8 | ForEach-Object { "single_front_$_" }) + 'single_front_new_1'
& $python open_p2p\prepare_training_windows.py --data-root $data --dataset "$data\single_front_merged_with_new" --sources $train --output "$work\windows"
& $python open_p2p\train_p2p_pretrained_bc.py --run "$work\windows" --output "$work\bc_run" --steps 1500 --evaluate-every 250
& $python open_p2p\evaluate_p2p_pretrained_bc.py --checkpoint "$work\bc_run\p2p_bc.pt" --summary "$work\bc_run\summary.json" --output "$work\bc_run\deployment_replay.json"
```

This experiment uses `single_front_9` for selection and reserves
`single_front_10` and `single_front_new_2` for regression. Fire labels describe
button actions, not confirmed hits. The GameScaling offline baseline below
predicts actions without executing them.

### Offline full-match BC baseline

From the checkout on Windows, use the capture environment (PyAV) for conversion
and the GPU environment for training. Both commands require fresh output directories.

```powershell
$data = '..\data\20261201_match_bc_v0'
& .\.venv\Scripts\python.exe open_p2p\prepare_match_bc.py --development '..\data\20261128_valorant_match2' --external '..\data\20261101_valorant_sample\视频包' --output $data
& ..\.venv-gamescaling\Scripts\python.exe open_p2p\train_match_bc.py --data $data --output '..\others\temp\experiments\open_p2p\training-runs\match_bc_reproduction' --balance
```

Each decision uses the latest available frame on a 250 ms grid; eight observations
form a causal sequence. Windows never cross a round or a recording break.
Labels are held state at interval end (masked when unknown), press/release
occurrence, raw mouse displacement and wheel totals over the following interval.
These aggregates do not preserve the order of multiple taps inside one interval.
The head reads frozen official Open-P2P context features and normalized cursor
coordinates plus an availability flag. No teacher actions, OCR, text summaries
or future frames are inputs. The head checkpoint requires the official backbone;
it is not compatible with the mouse-only practice-range executor.

Rounds 5, 11, 17 and 23 of the development match select the checkpoint; the
second session is evaluated separately. For the balanced head, thresholds are
computed only from training scores and action prevalence. The previous-action
reference uses the human action from the preceding interval, not model feedback.

## 正式路线 v0.2 单件滚动闭环候选

在项目根目录使用原单件数据索引 others/temp/va13_retrain/data/rows.json、对应 npz、v0.1 以及 CUDA。旧目录名仅指缓存来源。训练只修改原有 head。首次运行或数据与协议变化时重建特征。

```bash
RUN=long1 EPOCHS=280 MOTION_WEIGHT=1 python -Bu repo/open_p2p/train_va12_feedback.py --refresh
python -Bu repo/open_p2p/evaluate_va12_feedback.py others/temp/va12_feedback/long1
```

按训练折 60 段画面与 8 个目标交叉组合，从 v0.1 教师按键事件压缩得到后续动作序列，加入无画面反馈时的空动作样本。验证折 6 段用于选择检查点。metrics.json 是原始首步评估。decoded.json 使用观测台解码器并分别测试正常、延迟 200 ms、冻结首帧。它不会让录制的界面对动作真正做出反应。测试录像已用于多轮调试。

## v0.2 动作历史与视觉微调

本轮沿用 v0.1 网络。训练数据来自既有单件窗口和 Windows 20261219_150422_004494 反馈帧，第二组 20261219_150613_397653 不用于梯度或选择训练轮次。固定使用早期记录目录，旧输入记录的下方右半块是当时模型看到的画面。以每段数据组合不同目标，训练时用既有 UI 标注框中心监督绝对落点，用中间状态、延迟画面、已打开画面构造剩余动作标签。这是训练阶段的任务知识。启动器没有框坐标、状态识别器或任务流程表。

在项目根目录复现。训练依赖原有 others/temp/va13_retrain/data 下的 rows.json 和 npz、原 Windows 输入记录、models/va_v0.1 以及 CUDA。修改视觉编码或数据源后需刷新特征。

```bash
RUN=wide LR=.0015 EPOCHS=240 python -Bu repo/open_p2p/train_va12_context.py --refresh
FROM=wide RUN=visionhigh LR=.00002 STEPS=9 python -Bu repo/open_p2p/tune_va12_vision.py
FROM=visionhigh RUN=visionplus LR=.000025 STEPS=13 python -Bu repo/open_p2p/tune_va12_vision.py
python -Bu repo/open_p2p/evaluate_va12_context.py others/temp/va12_context/visionplus
python -Bu repo/open_p2p/check_va12_transfer.py visionplus
python -Bu repo/open_p2p/check_va12_legacy.py visionplus
```

训练先更新已有 head，后续解冻 enc.mlp。模型输出形状 [1,12,4]，按六个时间步理解。第 i 行前两项是 B 与点击概率，后两项是相对画面中心的位置。第 i+6 行前两项为移动和结束概率。每次使用第 0 步。实际移动按 960×540 的绝对目标映射到窗口。执行完成后才采样，成功发送的按键类型进入历史。按键通道、移动、结束均由模型输出。此版本与历史 v0.2 的输入和解码协议不同。

report.json 中 regular 和 delay 是录制画面回放，旧操作会主动改变画面，不能测量新动作的真实效果。open 从第 3 帧起播，不能保证每段都打开。frozen 重复首帧。feedback 开头的实验使用可切换的两个界面快照模拟按键反馈，未模拟余额、购买成功或失败。跨目标测试重用 4 组画面共 32 项，不能视作 32 次独立实测。旧录像反复用于调试，最终仍以真机录像验收。

发布目录与工具同步后运行 `PYTHONPATH=.:tools/test_va:repo/open_p2p python -B repo/open_p2p/check_va12_device.py`。它使用真实权重、模拟窗口与模拟 Pico，验证第二组目标在启动器内的调用，不会连接设备。

### v0.2 第三轮延迟纠错
从 visionplus 续训。使用 154554 与 155733 的实际输入，155906 与 154755 未参与梯度。以下命令在项目根目录运行。

```bash
LATENCY=1 RUN=latency FROM=visionplus LR=.000012 STEPS=9 python -Bu repo/open_p2p/tune_va12_vision.py
EXPOSURE=1 LATENCY=1 RUN=exposure FROM=latency LR=.000012 STEPS=7 python -Bu repo/open_p2p/tune_va12_vision.py
python -Bu repo/open_p2p/check_va12_latency.py visionplus exposure
python -Bu repo/open_p2p/evaluate_va12_context.py others/temp/va12_context/exposure
python -Bu repo/open_p2p/check_va12_transfer.py exposure
python -Bu repo/open_p2p/check_va12_legacy.py exposure
```

延迟检查的首个反馈帧使用保存的真实模型输入。后续由按键切换录制快照，缺失商店图像用同一场景其他任务补齐。反馈延迟按推理步计，不能等同于实测耗时。没有实际成交信号。

第四轮单件结束监督，根目录设置 PYTHONPATH=.:tools/test_va:repo/open_p2p。以 exposure 为教师，运行 tune_va12_terminal.py，再分别运行 check_va12_terminal.py exposure terminal_keep、check_va12_latency.py terminal_keep 和 check_va12_legacy.py terminal_keep。脚本均位于 repo/open_p2p/。固定输入评估包含纠错训练帧，不代表真机成功率。联合微调对照用 TERMINAL=1 EXPOSURE=1 LATENCY=1 RUN=terminal2 FROM=exposure LR=.000006 STEPS=5 python -Bu repo/open_p2p/tune_va12_vision.py。

## Ordered closed-loop candidate (VA v0.3)

Run from the workspace root on CUDA. Use the released v0.2 weights, the
original split and extra windows under `others/temp/va13_retrain/data`,
and the v0.2 Windows recordings. Start with a fresh `others/temp/ordered`
directory after changing any inputs, splits or preprocessing. Intermediate
feature caches are local to this exact experiment.

```bash
export PYTHONPATH=.:tools/test_va:repo/open_p2p
python -u repo/open_p2p/train_ordered.py --mix --feedback
python -u repo/open_p2p/align_ordered.py feedback
python -u repo/open_p2p/refine_ordered.py
candidate=others/temp/ordered/feedback/dynamic/refine
python -u repo/open_p2p/check_ordered.py "$candidate" --final
python -u repo/open_p2p/check_ordered_runtime.py "$candidate"
```

Each package maps the entire ordered instruction to a single seven-integer
input. In this package only, fields at zero-based indices 3 and 6 carry
additional item IDs. The original task records keep their canonical encoding.
The mapping contains no coordinates or actions. The same instruction is
passed at every inference. No graph changes are required.

The training pipeline combines annotated observations, counterfactual goal
orders, delayed feedback and supervised waypoint targets. It mixes features
across compatible histories, aligns the existing visual projection, and
resamples goal and background pairs to train the existing goal and action
layers. A three-item goal is synthetic. The training data do not establish
recovery from a failed purchase. The historical e1 policy is never loaded.

Delayed replay includes training views. Later Windows views are development
probes. The final check also samples frames from held-out match windows and
archived e1 videos. The runtime probe uses the actual loader and simulated
post-click observations. All scores describe predicted actions and target
regions. Confirm transactions separately on Windows.

For the second candidate run `python -u repo/open_p2p/correct_ordered.py`
after the previous steps. This uses two reviewed Windows sessions, excludes
the expired final trial and distills the original head on replay examples.
Evaluate `others/temp/ordered/keep` with the same checks. The training
diagnostic uses a stricter 19-pixel center tolerance than rectangle hits.
