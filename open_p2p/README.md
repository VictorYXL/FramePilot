# OpenP2P 训练与评测

从项目根目录运行。训练和正式评测代码由本仓库维护，依赖与权重按项目目录布局读取。

| 操作 | 命令 |
|---|---|
| 离线评测购买动作 | `python repo/open_p2p/evaluate_goal.py` |
| 训练并导出购买模型 | `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python repo/open_p2p/chunk_more.py`（Linux） |
| 准备多商品示范 | `python repo/open_p2p/prepare_basket.py` |
| 训练 e1 并导出 | `python repo/open_p2p/train_basket.py` |
| 离线评测 e1 | `python repo/open_p2p/evaluate_basket.py` |

e1 使用冻结的 v1.1 权重和 20 局示范。数据划分依赖两批 rows.json 和 pilot20/resume20_audit.json。训练会覆盖 models/va_e1/policy.pt，发布时同步更新 Windows 观测台的 SHA256。离线区域仅用于评测，结果分别统计录像原始目标和重组指令。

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

## 已撤下的旧 v1.3 基于 e1 的闭环实验

在项目根目录运行。保留 e1 TorchScript 网络，微调已有的 base.head。训练需要 e1 窗口索引、原始录像及两次 Windows 记录 20261218_230256_154642 和 20261218_231300_753765。图像打包和动作标签协议共用 tools/test_va/va_protocol.py。

```bash
python repo/open_p2p/prepare_va13.py
python repo/open_p2p/prepare_va13_extra.py
python repo/open_p2p/train_va13.py
```

另需补标结果、20261219_123627_195766 录像及 others/temp/va13_retrain/async/calibration/policy.pt 中间检查点。缓存为同级 async/sequence.pt。候选保存在 others/temp/va13_retrain/async/policy.pt。默认重新提取特征。仅在输入数据、协议和基线完全一致时可用 --reuse-cache。训练不会覆盖已发布模型。发布时将候选复制到 models/va_v1.3/policy.pt，沿用 e1 的 goals.json，更新 tools/test_va/observer.py 与模型说明里的 SHA256。

用 python repo/open_p2p/evaluate_va13.py 评测已发布模型。模拟只使用留出录像的离散画面，实际成交需要 Windows 验收。旧版 GRU 与这套输入及输出协议不兼容。

连续轨迹实验按 40、50、60、80 ms 采样，额外补标的前三段双件只用于本轮开发。它们参与过早期模型实验，不能作为独立测试集。当前训练脚本用于新候选，旧发布训练快照保存在 others/temp/va13_retrain/async/published_train.py。运行以下命令评估时，候选目录须同时包含 policy.pt 和 goals.json，目录名为 va_v1.3。

```bash
python repo/open_p2p/evaluate_va13.py others/temp/va13_retrain/async/va_v1.3 --dev
python repo/open_p2p/evaluate_va13.py others/temp/va13_retrain/async/va_v1.3 --step-ms 40
```

回放中移动推进录像，等待保持画面，达到动作上限即超时。模拟没有真实鼠标反馈。改变步长只改变移动时采样间隔。使用 --output 指定报告保存位置，避免覆盖同一折同一步长的记录。
