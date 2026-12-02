# FramePilot

FramePilot collects practice-range demonstrations, aligns captured frames with
acknowledged actions, trains visual policies and evaluates them on held-out
recordings. Model evaluation is part of the repository; local unit tests and
hardware diagnostics live outside it. Run the following from the checkout.

| Stage | Entry points |
|---|---|
| Capture | `static_target\collect_static_target.py` records frames, video and input streams; `src\yolo_rule_teacher.py` is the practice-range demonstration policy. |
| Convert and label | `static_target\annotate_clean.py` and `link_shot_evidence.py` process **already reviewed** episodes; `export_range_video.py` exports a saved-frame session to MP4. |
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
$work = '..\others\experiments\open_p2p'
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
& ..\.venv-gamescaling\Scripts\python.exe open_p2p\train_match_bc.py --data $data --output '..\others\experiments\open_p2p\training-runs\match_bc_reproduction' --balance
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

## Run

In a vLLM runtime with GPU support, load the checkpoint once. For example, from
the repository root in PowerShell:

```powershell
vllm serve ..\models\GameScaling-0.8B-S3 --served-model-name gamescaling --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 8192 --max-num-seqs 1
```

Use the checkpoint's own chat template and do not enable a reasoning parser.
The client has separate dependencies and does not require PyTorch or a GPU.
From another terminal in the repository root:

```powershell
uv run --python 3.12 python src\replay.py path\to\gameplay.mp4
```

The default endpoint is `http://127.0.0.1:8000/v1`. To use another trusted
server, set `FRAMEPILOT_BASE_URL`; sampled images are sent to that endpoint.

### Optional GitHub Copilot client

Select `--provider github-copilot --model MODEL_ID` in either replay or live
mode. Use a vision-capable model available to your Copilot account. Authenticate
with the SDK-supported `COPILOT_GITHUB_TOKEN` environment variable or an
existing supported CLI login. FramePilot does not read other projects' token caches.

```powershell
uv run --extra copilot python src\live.py --window "VALORANT" --steps 1 --provider github-copilot --model MODEL_ID
```

This explicitly sends the sampled JPEG and action prompt to GitHub Copilot;
use only images approved for that service. Each frame is a separate model call
and may consume credits. No tools are requested and no previous frames are
included. The response is parsed with the same action parser as vLLM. The
default provider remains vLLM and does not require the Copilot SDK.

Both providers currently emit GameScaling text. In live mode,
`GameScalingPolicy.act(jpeg, window_size)` converts it into an `ActionChunk`:
each step has a duration in microseconds, held keys/buttons, relative mouse
units, and scroll notches. The policy spreads the predicted mouse total over
six steps using the original window size (not the resized model image) and
places scroll in the first step. Preview prints these steps; the executor
plays them as supplied. Replay logs retain the original per-mille predictions.

## Replay artifacts

`gameplay.actions.jsonl` is written beside the video. Every 200 ms of video
time, the client selects the latest presented frame and requests one action
chunk. Timestamps are integer microseconds relative to the first presented
frame, not capture-clock timestamps. The last prediction may extend past EOF.
Each line includes the decision interval, frame index and timestamp, raw model
reply, parsed mouse motion (per mille), scroll notches, six groups of held keys,
and request latency in milliseconds. Malformed replies have a null action and
a parse error, not a fabricated no-op. Interrupted runs leave `.jsonl.partial`;
only a completed replay replaces the final output.

## Live Windows window

On Windows 10/11, use the exact title of a restored window. Start with a
snapshot; this does not contact the model or send input:

```powershell
uv run python src\live.py --window "VALORANT" --snapshot window.png
uv run python src\live.py --window "VALORANT" --steps 3
```

The second command captures the selected HWND using Windows Graphics Capture,
calls the local endpoint and prints predictions without acting. Each decision
waits up to five seconds for a newly delivered frame; there is no queued-frame
or full-desktop fallback. Check the snapshot against the actual game view
before enabling input.

For GameScaling in the practice range, add `--practice-range` to live preview
or execution. This uses the upstream system-prompt template with VALORANT range
rules, five prior frame/action pairs (without past reasoning), reasoning enabled
via `<think>` prefill, a 2048-token output budget, 854x480 frames, and temperature 1.
The model remains GameScaling-0.8B-S3. Idle predictions remain valid;
increased activity is not a measure of aiming quality. Replay defaults stay
unchanged.

The unmodified template in `src\llm_client\prompts\gamescaling_system.txt` is from
[THUSI-Lab/GameScaling](https://github.com/THUSI-Lab/GameScaling/tree/2ceefe807531bb3b9b8059a3f9e49e4949f5ea25),
under Apache-2.0 (license included beside the template). Only its game-name,
rules and key-binding placeholders are filled at runtime. This aligns the
inference settings, not the game environment or paused-clock evaluation.
Recorded runs include `config.json` with the full prompt and settings, plus
completion usage and finish reason in the trace. Invalid or unsupported actions
are reported and not kept as executed history.

Only for an application you are authorized to control, add `--execute --port COM4`
to send input through Pico. You have five seconds to focus the target. Hold
F12 or switch away to stop before further input; held keys/buttons are
released after each 200 ms chunk. Unsupported keys abort the chunk. A relative
mouse unit is not a calibrated camera angle; Windows settings and the target
application affect the result. Input is not guaranteed to be accepted by a
game. Do not interact with other windows while running this mode.

### Pico executor

For an authorized local test, use `scripts\play_range.cmd` (an alias for
`scripts\play_range_pico.cmd`) from the repository root
in an administrator terminal if the game runs elevated. The live runner retains
its input-integrity preflight.
It uses the already-installed partner SDK at
`..\tools\partner\va-input-sim-for-rd`, the existing board firmware, and data port `COM4`.
Close other serial tools before starting. The local model must already be running.
The Script2Play launcher waits five seconds, then controls for 30 seconds. Focus
VALORANT during the countdown. Focus loss does not stop the run; keep the game
focused throughout. At the deadline, no new actions are sent and an active Pico
chunk is interrupted with input release. The run prints the location of frames
and raw predictions.

The equivalent live options are `--execute --practice-range --ready-key
--port COM4 --duration 30`; use `--pico-sdk PATH` for another SDK location.
`--duration` and `--steps` are mutually exclusive. The range prompt asks the model
to aim at a robot's head before firing; this is guidance, not an aiming guarantee.
Pico is the only executor, including for direct `src\live.py` calls.
Execution requires `--port`; preview never opens the serial port.
The adapter checks PONG, requires acknowledgements, releases inputs after each
chunk and on exit, and never retries motion or falls back to Windows input.
The supplied firmware has no scroll command: an entire prediction containing
scroll is logged as unsupported and skipped, not partially executed.
If serial communication fails, release cannot be guaranteed; disconnect the
board if input remains held. No firmware or USB identity changes are made.

`scripts\play_range_pico.cmd` runs `src\script2play_live.py` and requires the local
`script2play` server. It uses the current game window and records a trace.
The mouse conversion is calibrated from the observed 60-count Pico movement
and capped at 127 counts per 50-ms report. This is a local calibration, not a
general guarantee for other sensitivities or resolutions.

## Script2Play screenshot trial (read-only)

`src\script2play_probe.py` evaluates saved screenshots without opening a serial
port or importing an input executor. It uses Script2Play's brief prompt,
832-pixel-wide bicubic JPEGs (quality 88), one image without history, no thinking,
temperature 0.8, top-p 0.99 and a 48-token budget. Stop token IDs come from the
downloaded checkpoint. Invalid or truncated responses are logged as errors,
never replaced with idle actions.

The reference request is documented in
[Script2Play inference](https://github.com/AssetTool-Labs/script2play-inference/tree/36b740d36e68b27670f31285fd699f354dedcac5).
The default prompt label/task are adapted to VALORANT. For the reference Doom
label, pass `--game-label "Roblox doom"` and a task beginning with
`Control the Doom player to complete the task:`.

Download `GameIntelligenceLab/Script2Play-4B` revision
`0e71811b045e0cbf9c4a0b2cbeb141ed25f91e63` into `..\models\Script2Play-4B`.
After stopping the existing inference server, run `scripts\serve_script2play.cmd`.
The server binds only to localhost port 8000 and uses the existing sibling
`.venv-gamescaling` environment. Do not run both model servers at once.
The launcher disables FlashInfer sampling on Windows and profiles one
832-by-480 image with video disabled, avoiding an unnecessary large video warmup.
`scripts\serve_gamescaling.cmd` restores the previous model after stopping Script2Play.

```powershell
.\.venv\Scripts\python.exe src\script2play_probe.py path\to\frame.png --repeat 3 --out path\to\script2play-check
```

The new output directory contains the exact input JPEGs, prompt/request settings,
raw responses, usage, latency and parsed actions. Script2Play predicts **four
50-ms groups**, not GameScaling's six groups. Its mouse values use a reference
gain of **0.15 view degrees per model unit**, not screen per-mille or calibrated
Pico counts. The probe does not execute them or claim a hit based on a fire prediction.

The current model card does not state a license and the repository has no license
file. Public download availability is not confirmation of commercial or
distillation permission; verify those terms with the authors before such use.