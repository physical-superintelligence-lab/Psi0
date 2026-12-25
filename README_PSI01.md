<h1 align="center">Ψ₀.₁: A Steerable Humanoid VLA Model <br/> for Long-Horizon Loco-Manipulation</h1>

<p align="center">
  <img src="assets/media/psi01_teaser.jpg" alt="Psi0.1 teaser image" />
</p>

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2612.06431-df2a2a.svg)](https://arxiv.org/abs/2612.06431)
[![Static Badge](https://img.shields.io/badge/Project-Page-a)](https://psi-lab.ai/Psi01)
[![Model](https://img.shields.io/badge/Hugging%20Face-Model-yellow)](https://huggingface.co/USC-PSI-Lab/psix-model)
[![Data](https://img.shields.io/badge/Hugging%20Face-Data-pink)](https://huggingface.co/datasets/USC-PSI-Lab/psix-data)
[![License](https://img.shields.io/badge/License-Apache2.0-blue.svg)](./LICENSE)

</div>

Contributors: [Hongyi Jing](https://hongyijing.me/)\*, [Jionghao Wang](https://shanemankiw.github.io/)\*, [Songlin Wei](https://songlin.github.io/)\*, [Weiduo Yuan](https://weiduoyuan.com/), [Liang Heng](https://liangheng121.github.io/), Haoyi Lin, [Yunwan Fu](https://yunwanfu.github.io), Junsoo Kim, Andrew Park, [Xiawei Liu](https://www.xiaweiliu.com/), [Muchen Xu](https://www.muchenxu.com/), [Xin Li](https://people.tamu.edu/~xinli), [Wenping Wang](https://engineering.tamu.edu/cse/profiles/Wang-Wenping.html), [Di Huang](https://www.linkedin.com/in/dih024/), [Yue Wang](https://yuewang.xyz/)

\* Equal contribution

-------

$\Psi_{0.1}$ is a steerable humanoid vision-language-action (VLA) model for long-horizon loco-manipulation.
A predictor turns the instruction and the current view into an image of the near future, the
$\Psi_{0.1}$ VLA turns that image into whole-body actions, and [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl)
executes them on the Unitree G1. The VLA is pre-trained on human egocentric video and post-trained on
about 100 hours of humanoid data.

<details>
<summary>[Optional] Expand to know more about Ψ₀.₁.</summary>

$\Psi_{0.1}$ is built for *explicit steerability*: besides the current observation, the VLA receives a
future image of where the robot should be a moment later, which keeps it on the instructed task
instead of falling back to familiar behaviors. The system has three parts. The **predictor**, a
time-conditioned image world model, turns the instruction and the current observation into a future
image, while a subtask predictor decides when to switch to the next subtask. The **planner**, a VLA,
predicts the action chunk that moves the robot from its current state toward that image. The
**controller**, SONIC, executes the actions on the whole body. The planner's VLM is pre-trained on
800 hours of egocentric human video from EgoDex to predict action chunks of varying lengths between
a frame and a later frame, and its action expert is post-trained on 100 hours of real-robot data
retargeted into the SONIC token space.

<p align="center">
  <img src="assets/media/psi01_arch.jpg" alt="Psi0.1 overview" />
</p>
</details>

<p></p>

## Table of Contents

- [Finetune Ψ₀.₁ on Unitree G1 with SONIC](#finetune)
  - [Installation](#installation)
  - [Data](#data)
  - [Fine-Tuning](#fine-tuning)
  - [Open-Loop Evaluation](#open-loop-evaluation)
  - [Deployment](#deployment)
- [Simulation](#simulation)
  - [Install SIMPLE](#install-simple)
  - [Data Generation](#data-sim)
  - [Fine-Tuning](#fine-tuning-sim)
  - [Evaluation in SIMPLE](#evaluation-in-simple)
- [Reproduce Ψ₀.₁: Pre-Training and Post-Training](#pre-post-train)
  - [Pre-Train VLM](#pre-train-vlm)
  - [Post-Train Action Expert](#post-train-action-expert)
- [Checkpoints](#checkpoints)
- [Troubleshootings](#troubleshootings)
- [Citation](#citation)
- [License](#license)

<a id="finetune"></a>
## Finetune Ψ₀.₁ on Unitree G1 with SONIC

Ψ₀.₁ drives the G1 through [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl): the policy
outputs a 64-D SONIC body token, the Dex3 hand joints and, on a G1 with the 2-DoF neck, the neck
angles. Two embodiment tags cover the G1:

| Tag | Robot | State / action |
|---|---|---|
| `psix_g1_sonic_neck` | G1 with the 2-DoF neck, ZED Mini head camera | 45 / 80 |
| `psix_g1_sonic` | G1 without the neck, onboard RealSense | 43 / 78 |

### Installation

Ψ₀.₁ uses the same environment as Ψ₀. Follow the Ψ₀ [installation](README_PSI0.md#installation),
then set up `.env` from `.env.sample` (`WANDB_API_KEY`, `WANDB_ENTITY`, `PSI_HOME`).

### Data

#### Recording

Record teleoperation episodes with the SONIC data exporter of
[GR00T-WholeBodyControl](https://github.com/physical-superintelligence-lab/GR00T-WholeBodyControl/tree/neck-clean)
([data collection](https://github.com/physical-superintelligence-lab/GR00T-WholeBodyControl/blob/neck-clean/docs/source/tutorials/data_collection.md)). Each recording session is a LeRobot dataset with
`observation.state`, `action.motion_token`, the ego-view video and, with the neck,
`observation.neck_state` / `action.neck`.

#### Convert to the Ψ₀.₁ format

```bash
PYTHONPATH=src python scripts/data/raw_sonic_to_psix_lerobot.py \
    /data/2026-10-13-17-51-30 /data/2026-10-14-09-00-00.tar.gz \
    --out $PSI_HOME/data/raw_lerobot/pick_bottle \
    --prompt "Pick the bottle and place it on the cart"
```

The sources are recording directories or `.tar.gz` archives. The embodiment tag is set from the
recording (with or without the neck).

#### Train / val split

```bash
python scripts/data/split_lerobot_train_val.py \
    --src   $PSI_HOME/data/raw_lerobot/pick_bottle \
    --train $PSI_HOME/data/lerobot_humanoid/pick_bottle/train \
    --val   $PSI_HOME/data/lerobot_humanoid/pick_bottle/val \
    --val-episodes 6,10,16
```

`--val-episodes` lists the source episodes that go to val (pick a few that cover every scene);
the rest go to train. The source dataset is kept, and both splits share its statistics.

#### Released data

Download the fine-tuning data from [psix-data/finetune](https://huggingface.co/datasets/USC-PSI-Lab/psix-data/tree/main/finetune)
and unzip it into `$PSI_HOME/data/lerobot_humanoid`.

### Fine-Tuning

Fine-tuning trains the action expert from the post-trained checkpoint and keeps the VLM frozen.
Download the VLM and the action expert ([Checkpoints](#checkpoints)), then:

```bash
bash scripts/train/psix/finetune-sonic-psix.sh
```

By default it trains on `pnp_steering`. For your own data, set `FINETUNE_DATA` to the folder with
its `train/` and `val/`, e.g. `FINETUNE_DATA=$PSI_HOME/data/lerobot_humanoid/pick_bottle`.
Checkpoints fine-tuned on the two released datasets are also released ([Checkpoints](#checkpoints))
and can be deployed directly.

The script defaults to 8 GPUs, batch size 32 per GPU (global 256) and 20k steps, and trains `psix_g1_sonic_neck`.
For a G1 without the neck, change the tag to `psix_g1_sonic`, drop
`action.neck` from the action keys, and keep the action / state padded to 80 / 45. Runs are written to
`.runs/psix_finetune/<run>`.

> 🖥️ Change the GPUs with `CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train/psix/finetune-sonic-psix.sh`.

### Open-Loop Evaluation

Compare predicted and ground-truth action chunks on one val episode, per action part (hand joints,
body token, neck):

```bash
python examples/psix/openloop_eval.py --run-dir .runs/psix_finetune/<run> --ckpt-step 20000 \
    --data psix_g1_sonic_neck:$PSI_HOME/data/lerobot_humanoid/pick_bottle/val --eps-idx 0
```

Without `--data` it evaluates on the training data of the run.

### Deployment

At run time the subtask predictor gives the current subtask of the task, the world model
turns the subtask and the camera frame into a future image, and the Ψ₀.₁ VLA turns the camera frame,
robot state, task and future image into actions.

#### Serve Ψ₀.₁

```bash
CHECKPOINT_DIR=.runs/psix_finetune/<run> bash scripts/deploy/serve_psix_rtc.sh
```

The server listens on port 8014 and picks the RTC mode from the checkpoint. `CHECKPOINT_STEP` picks
a checkpoint (default: latest).

#### Serve the subtask predictor and the world model

We test on two RTX 5090s: one serves Ψ₀.₁ and the subtask predictor, the other the world model. The three
servers are independent and the client only needs their addresses, so they can also run on three GPUs.

Subtask predictor, in this repository:

```bash
python src/psi/deploy/serve_psix_hlp.py --port 8015 --checkpoint $PSI_HOME/cache/checkpoints/hlp/psix_hlp
```

World model, in [Psi01-ImgWM](https://github.com/physical-superintelligence-lab/Psi01-ImgWM) after its
[Setup](https://github.com/physical-superintelligence-lab/Psi01-ImgWM#setup):

```bash
bash examples/download_psix_image_wm.sh
python -m cosmos_framework.scripts.serve_image_wm --host 0.0.0.0 --quantize fp8 --compile \
    --checkpoint-path examples/checkpoints/imgwm/psix_image_wm_nano
```

The world model listens on port 8016; for a G1 without the neck add `--camera realsense` to the world model
and `--source he_g1` to the subtask predictor. On an RTX 5090 a reply takes
about 0.5 s (subtask predictor) and 0.3 s (world model). To fine-tune them on your own data, see the
[subtask predictor](src/psi/psix_hlp/README.md#fine-tuning) and
[world model](https://github.com/physical-superintelligence-lab/Psi01-ImgWM/blob/main/docs/psix_image_world_model.md#fine-tuning) guides.

#### Run on the robot

Start the camera / neck server, the SONIC whole-body controller and the Ψ₀.₁ client as described
in [README_PSIX.md](https://github.com/physical-superintelligence-lab/GR00T-WholeBodyControl/blob/neck-clean/README_PSIX.md) of
[GR00T-WholeBodyControl](https://github.com/physical-superintelligence-lab/GR00T-WholeBodyControl/tree/neck-clean).

<a id="simulation"></a>
## Simulation

We use [SIMPLE](https://github.com/physical-superintelligence-lab/SIMPLE) to benchmark Ψ₀.₁ on the
G1 pick-and-place steering tasks with the SONIC whole-body controller.

### Install SIMPLE

Follow the SIMPLE [SONIC setup](https://github.com/physical-superintelligence-lab/SIMPLE/blob/main/docs/source/sonic-wbc/setup.md).
The steering tasks run on SONIC v1.1; download it once, in SIMPLE:

```bash
hf download nvidia/GEAR-SONIC sonic_v1_1/model_encoder.onnx sonic_v1_1/model_decoder.onnx \
  sonic_v1_1/observation_config.yaml --local-dir third_party/GR00T-WholeBodyControl/gear_sonic_deploy/policy
```

<a id="data-sim"></a>
### Data Generation

> We also provide the teleoperated pick-and-place steering data at [psix-data/simple](https://huggingface.co/datasets/USC-PSI-Lab/psix-data/tree/main/simple). To use it, jump to [Fine-Tuning](#fine-tuning-sim).

Record teleoperation episodes in SIMPLE: see the SIMPLE
[teleoperation](https://github.com/physical-superintelligence-lab/SIMPLE/blob/main/docs/source/sonic-wbc/teleoperation.md) docs.
Convert them to the Ψ₀.₁ format in this repository, then split them as in [Train / val split](#train--val-split):

```bash
PYTHONPATH=src python scripts/data/simple_to_sonic_psix_lerobot.py \
    /path/to/SIMPLE/data/teleop_wbc/simple/<task> --out $PSI_HOME/data/raw_lerobot/simple_pnp
```

<a id="fine-tuning-sim"></a>
### Fine-Tuning

> You can skip fine-tuning and download our released [checkpoints for SIMPLE](https://huggingface.co/USC-PSI-Lab/psix-model/tree/main/simple).

Download the SIMPLE data and extract it:

```bash
hf download USC-PSI-Lab/psix-data simple/SIMPLEPnpSteering.zip --repo-type=dataset --local-dir=$PSI_HOME/data
unzip $PSI_HOME/data/simple/SIMPLEPnpSteering.zip -d $PSI_HOME/data/lerobot_humanoid
```

Fine-tune as for a G1 without the neck ([Fine-Tuning](#fine-tuning)): in
`scripts/train/psix/finetune-sonic-psix.sh`, change the tag to `psix_g1_sonic`, drop `action.neck`
from the action keys, and keep the action / state padded to 80 / 45. Then:

```bash
FINETUNE_DATA=$PSI_HOME/data/lerobot_humanoid/SIMPLEPnpSteering bash scripts/train/psix/finetune-sonic-psix.sh
```

### Evaluation in SIMPLE

This guide assumes running the three servers and SIMPLE on a stand-alone workstation with NVIDIA GPU.

#### Serve Ψ₀.₁, the subtask predictor and the world model

Ψ₀.₁, in this repository, with the released checkpoint or your own run (`.runs/psix_finetune/<run>`):

```bash
hf download USC-PSI-Lab/psix-model --include 'simple/psi0.1/*' --local-dir $PSI_HOME/cache/checkpoints
CUDA_VISIBLE_DEVICES=0 CHECKPOINT_DIR=$PSI_HOME/cache/checkpoints/simple/psi0.1 bash scripts/deploy/serve_psix_rtc.sh
```

Subtask predictor, in this repository:

```bash
CUDA_VISIBLE_DEVICES=1 python src/psi/deploy/serve_psix_hlp.py \
    --checkpoint $PSI_HOME/cache/checkpoints/hlp/psix_hlp --source he_g1
```

World model, in [Psi01-ImgWM](https://github.com/physical-superintelligence-lab/Psi01-ImgWM) after its
[Setup](https://github.com/physical-superintelligence-lab/Psi01-ImgWM#setup), with its SIMPLE fine-tune:

```bash
hf download USC-PSI-Lab/psix-model --include 'simple/imgwm/*' --local-dir examples/checkpoints
sed -i "s#^\( *vae_path:\).*#\1 $PWD/examples/checkpoints/wan22_vae/Wan2.2_VAE.pth#" examples/checkpoints/simple/imgwm/config.yaml
CUDA_VISIBLE_DEVICES=2 python -m cosmos_framework.scripts.serve_image_wm \
    --camera zed_mini --checkpoint-path examples/checkpoints/simple/imgwm
```

#### Run the Evaluation in SIMPLE

Download the evaluation episodes and extract them, in SIMPLE:

```bash
export data=G1WholebodyTabletopPickNPlaceOneBothTeleop-v0
hf download USC-PSI-Lab/psix-data simple/$data.zip --repo-type=dataset --local-dir=data/teleop_wbc
unzip data/teleop_wbc/simple/$data.zip -d data/teleop_wbc/simple
```

Set the task and its first episode, `G1WholebodyTabletopPickNPlaceOneTeleop-v0` and 15 (one object) or
`G1WholebodyTabletopPickNPlaceBothTeleop-v0` and 35 (both objects, in order):

```bash
export task=G1WholebodyTabletopPickNPlaceOneTeleop-v0 start=15
```

We provide three domain randomization levels, `--dr-level` 0, 1 or 2. In SIMPLE:

```bash
SONIC_POLICY=sonic_v1_1 bash scripts/run_eval_wbc.sh simple/$task psix \
    --data-dir data/teleop_wbc/simple/$data/level-0 \
    --episode-start $start --num-episodes 5 --dr-level 0
```

The policy rollout videos will be found in folder `data/evals_wbc/episode_<id>/`.

<a id="pre-post-train"></a>
## Reproduce Ψ₀.₁: Pre-Training and Post-Training

### Pre-Train VLM

The VLM (Qwen3-VL-2B-Instruct) is pre-trained in two stages to predict FAST tokens of 48-D relative
end-effector actions, conditioned on the current frame, the task and a future frame.

Download and cache `Qwen/Qwen3-VL-2B-Instruct`:
```bash
python scripts/predownload_qwen3vl.py
```

#### Stage 1: EgoDex

Pre-compute the 48-D EgoDex actions as in Ψ₀ ([Pre-Train VLM](README_PSI0.md#pre-post-train)), then
convert EgoDex to the Ψ₀.₁ LeRobot format:

```bash
# train: part1-5 + extra
PYTHONPATH=src python scripts/data/raw_egodex_to_psix_lerobot.py \
    --data-root $PSI_HOME/data/egodex --out $PSI_HOME/data/lerobot/egodex
# val: the EgoDex test split
PYTHONPATH=src python scripts/data/raw_egodex_to_psix_lerobot.py \
    --data-root $PSI_HOME/data/egodex --out $PSI_HOME/data/lerobot/egodex_test --parts test
```

The action statistics (`assets/stats/egodex_stat_all_10hz_40.json`) and the FAST tokenizer
(`src/fast/egodex-rel-10w-40x48-v2048-s10`) are included. To rebuild them:

```bash
python scripts/data/calc_egodex_stats.py --relative --root-dir $PSI_HOME/data/egodex \
    --chunk-size 40 --upsample-rate 3 --output assets/stats/egodex_stat_all_10hz_40.json
python scripts/fast_psix.py --root-dir $PSI_HOME/data/egodex --chunk-size 40 --upsample-rate 3 \
    --stat-path assets/stats/egodex_stat_all_10hz_40.json --name egodex-rel-10w --scale 10
```

Train:
```bash
PSI_DATA_ROOT=$PSI_HOME/data/lerobot bash scripts/train/psix/pretrain-egodex-psix.sh
```

#### Stage 2: Humanoid Datasets

Download the 100 h humanoid data [psix-humanoid](https://huggingface.co/datasets/USC-PSI-Lab/psix-data/tree/main/psix-humanoid)
and unzip it into `$PSI_HOME/data/lerobot_humanoid`. It is used for both pre-training and
post-training.

Pre- and post-training read part of their future images from videos generated by the world model. Generate them once:

```bash
D=$PSI_HOME/data/lerobot_humanoid
python scripts/data/prepare_psix_data.py --only robot --root $D       # in this repository
bash examples/generate_wm_goal_tracks.sh examples/checkpoints/imgwm/psix_image_wm_nano \
    $D/wm_tracks $D/{g1_sonic,h1_sonic,g1_sonic_neck}/{train,val}      # in Psi01-ImgWM, one process per GPU
```

This adds `video.egocentric_wm` to every pack (about 9.4 M images); a rerun continues.

```bash
PSI_DATA_ROOT=$PSI_HOME/data/lerobot_humanoid VLM_INIT=<stage-1 checkpoint> \
    bash scripts/train/psix/pretrain-humanoid-psix.sh
```

Save the pre-trained VLM once training is done (set `run_dir` and `ckpt_step` in the script):

```bash
python scripts/save_pretrain_qwen3vl_backbone.py
```

### Post-Train Action Expert

Train the action expert on the humanoid packs with the pre-trained VLM frozen:

```bash
PSI_DATA_ROOT=$PSI_HOME/data/lerobot_humanoid PSIX_CKPT=<pre-trained VLM> \
    bash scripts/train/psix/posttrain-humanoid-psix.sh
```

Export a checkpoint for fine-tuning (VLM + `action_header.safetensors`):

```bash
python scripts/export_psix_ckpt.py .runs/psix_posttrain/<run>/checkpoints/ckpt_100000 <out_dir>
```

`<out_dir>` is then both `PSIX_CKPT` and `PSIX_ACTION_HEADER` of the fine-tuning script.

## Checkpoints

The released checkpoints on [HuggingFace psix-model](https://huggingface.co/USC-PSI-Lab/psix-model):

| Checkpoint | Description | Remote Directory |
|---|---|---|
| Ψ₀.₁ VLM | Pre-trained VLM (EgoDex + humanoid) | `psi0.1/pre.fast.humanoid.2610280911.ckpt100k` |
| Ψ₀.₁ Action Expert | Post-trained action expert (humanoid) | `psi0.1/postpre.humanoid.2611031516.ckpt100k` |
| Ψ₀.₁ PnP Steering | Fine-tuned on `pnp_steering`, ready to deploy | `psi0.1/finetune.pnp_steering.2611260902.ckpt20k` |
| Ψ₀.₁ Long-Horizon Steering | Fine-tuned on `long_horizon_steering`, ready to deploy | `psi0.1/finetune.long_horizon_steering.2611260903.ckpt20k` |
| Ψ₀.₁ Subtask Predictor | Subtask predictor, a Qwen3-VL-4B fine-tune | `hlp/psix_hlp` |
| Ψ₀.₁ World Model | Image world model, a Cosmos3-Nano fine-tune | `imgwm/psix_image_wm_nano` |
| Ψ₀.₁ SIMPLE | Fine-tuned on the SIMPLE pick-and-place steering data | `simple/psi0.1` |
| Ψ₀.₁ World Model SIMPLE | World model fine-tuned on the same data | `simple/imgwm` |

Download the selected models:

```bash
export CKPT_DIR=<Remote Directory>

python scripts/data/download.py \
  --repo-id=USC-PSI-Lab/psix-model \
  --remote-dir=$CKPT_DIR \
  --local-dir=$PSI_HOME/cache/checkpoints/$CKPT_DIR \
  --repo-type=model
```

Download the world model in [Psi01-ImgWM](https://github.com/physical-superintelligence-lab/Psi01-ImgWM): `bash examples/download_psix_image_wm.sh`.

## Troubleshootings

See the Ψ₀ [troubleshootings](README_PSI0.md#troubleshootings).

- **The world model server runs out of GPU memory at start:** it needs about 31 GB while loading and 19 GB after; use a
  free GPU.
- **`huggingface-cli: command not found`:** recent `huggingface_hub` ships `hf` instead, e.g. `hf download ...`.
- **`uv sync` cannot resolve the dependencies of Psi01-ImgWM:** install from the lock file, `uv sync --frozen ...`.

## Citation

```
@misc{jing2026psi01steerablehumanoidvla,
      title={${\Psi}_{0.1}$: A Steerable Humanoid VLA Model for Long-Horizon Loco-Manipulation},
      author={Hongyi Jing and Jionghao Wang and Songlin Wei and Weiduo Yuan and Liang Heng and Haoyi Lin and Yunwan Fu and Junsoo Kim and Andrew Park and Xiawei Liu and Muchen Xu and Xin Li and Wenping Wang and Di Huang and Yue Wang},
      year={2026},
      eprint={2612.06431},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.06431},
}
```

## License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.
