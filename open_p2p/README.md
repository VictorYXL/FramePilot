# OpenP2P 训练与评测

从项目根目录运行。训练和正式评测代码由本仓库维护，依赖与权重按项目目录布局读取。

| 操作 | 命令 |
|---|---|
| 离线评测购买动作 | `python repo/open_p2p/evaluate_goal.py` |
| 训练并导出购买模型 | `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python repo/open_p2p/chunk_more.py`（Linux） |
| 准备多商品示范 | `python repo/open_p2p/prepare_basket.py` |
| 训练 v1.2 并导出 | `python repo/open_p2p/train_basket.py` |
| 离线评测 v1.2 | `python repo/open_p2p/evaluate_basket.py` |

v1.2 使用冻结的 v1.1 权重和 20 局示范。数据划分依赖两批 rows.json 和 pilot20/resume20_audit.json。训练会覆盖 models/va_v1.2/policy.pt，发布时同步更新 Windows 观测台的 SHA256。离线区域仅用于评测，结果分别统计录像原始目标和重组指令。

离线评测默认读取 `models/va_v1.1/` 和 `others/temp/va_v1/` 的留出录像样本，无需游戏窗口。输出每段事件、顺序正确数和顺序正确样本的取整坐标误差。仅用于回放评估，不代表实机成功率。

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

## v1.3 闭环短炮实验

从项目根目录在 Linux 依次运行以下命令。

```bash
python repo/open_p2p/prepare_loop.py
python repo/open_p2p/train_loop.py
python repo/open_p2p/evaluate_loop.py
python repo/open_p2p/replay_loop.py
```

准备阶段依赖 v1.2 的 samples.json、原来的按局划分和原始视频。训练使用 v1.1 TorchScript 中的 OpenP2P 主干和 20261218_202818_208223 首次 Windows 自购短炮录像。训练会覆盖 models/va_v1.3/policy.pt，重新导出后需同步更新 tools/test_va/observer.py 校验值。结果位于 others/temp/va_v1.3/。evaluate_loop 对比滚动历史和重复当前帧的首步分类，replay_loop 通过模拟动作推进到下一个录像快照，无法验证真实鼠标移动和游戏成交。

通用调度见 repo/agent/runtime.py。单件购买动作约束和模型接口见 repo/agent/loop_policy.py，Pico 和截图接入见 tools/test_va/loop_session.py。各版启动方法见模型目录 README.txt。
