# Ψ₀.₁ Subtask Predictor

A Qwen3-VL-4B fine-tune. From one egocentric frame, the task and the subtasks so far, it answers whether to keep
going, switch to the next subtask, or stop:

```json
{"decision": "continue", "next_step": "Place the cup on the tray", "progress": 60}
```

| `decision` | Meaning | `next_step` |
| --- | --- | --- |
| `continue` | The subtask in progress is not finished. | The subtask that comes after it. |
| `switch` | The subtask in progress has just finished. | The subtask to start now. |
| `done` | The last subtask has just finished. | `__done__` |

`next_step` is the text the robot sends to the image world model
([Psi01-ImgWM](https://github.com/physical-superintelligence-lab/Psi01-ImgWM)). `progress` is the
percent of the current subtask that is done. The server builds the prompt from the task you send and the
subtasks it has committed:

```
Task: Pick the cup and put it on the tray.
Robot: psix_g1_sonic_neck
Speed: 500.0
Init: false
Memory: 1. Started Pick up the cup
<image>
```

## Data

```shell
python scripts/data/prepare_psix_data.py
```

It prepares `.data/psix_lerobot`: the robot, fine-tuning and human packs. For what it runs and for your own
recordings, see [`DATA_PREPARATION.md`](../../../scripts/data/DATA_PREPARATION.md).

## Training

```shell
bash scripts/train/psix/finetune-psix-hlp-base.sh [experiment] [--data.sources.he_g1.weight 30 ...]
```

It starts from Qwen3-VL-4B-Instruct at `.data/models/Qwen3-VL-4B-Instruct`
(`hf download Qwen/Qwen3-VL-4B-Instruct --local-dir .data/models/Qwen3-VL-4B-Instruct`). The script defaults to
8 GPUs, batch size 32 per GPU (global 256) and 6000 steps. Any config field can be set on its command line. Runs
are written to `.runs/psix_hlp_finetune/<run>`, with their `run_config.json`; to continue a run, start it again
with its `TIMESTAMP=` (the last part of `<run>`).

Change the GPUs with `CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train/psix/finetune-psix-hlp-base.sh`.

### Fine-tuning

Add your packs as `my_robot` in
[`finetune_psix_hlp_robot_config.py`](../config/train/finetune_psix_hlp_robot_config.py), then start from the
released checkpoint:

```shell
BASE_MODEL=.runs/hlp/psix_hlp/checkpoints/ckpt_6000 bash scripts/train/psix/finetune-psix-hlp-robot.sh
```

Your data make 20% of the draws and the humanoid packs the rest. It runs 1000 steps with the vision encoder
frozen and saves and evaluates every 250. This is a starting point, not a benchmarked recipe: keep the
checkpoint that does best on your held-out data (`eval/generate/my_robot/`), and serve it with
`--source my_robot`.

### In-loop evaluation

Every `generate_eval_steps` the run decodes held-out rows and logs, under `eval/generate/`, per region under
`eval/generate/{region}/` and per source under `eval/generate/{source}/`:

- `decision_acc`: the decision is right (near a subtask's end both `switch` and `continue` are);
- `text_exact`: the next subtask's text equals the label;
- `progress_mae`: the error of `progress`, in percentage points.

## Serving

```shell
hf download USC-PSI-Lab/psix-model --include 'hlp/psix_hlp/*' --local-dir .runs
python src/psi/deploy/serve_psix_hlp.py --checkpoint .runs/hlp/psix_hlp --port 8015
```

`POST /reset {task}` starts an episode and `POST /hlp` with a frame returns the subtask to execute (`instruction`)
and a `revision`. Once the robot runs that subtask, send its `revision` back as `executed_revision` with every
frame: until then the server answers `waiting: execution` and does not plan the next subtask. `--source` (default
`g1_neck`, the G1 with the neck camera; `he_g1` for a G1 without it) names the training source whose robot the
prompt describes.

## How samples are made

See the code: the sources and their weights in [`config/data_psix_hlp.py`](../config/data_psix_hlp.py), the
sampling in [`sampler.py`](sampler.py), the labels near a subtask's end in [`boundary.py`](boundary.py) (with a
diagram), and the augmentation in [`config/transform_psix_hlp.py`](../config/transform_psix_hlp.py).
