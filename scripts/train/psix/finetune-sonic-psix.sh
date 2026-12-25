#!/bin/bash
# Finetune the posttrained psix action expert on one sonic-neck teleop pack, VLM frozen.
# Same model as posttrain-humanoid-psix.sh (12-block MMDiT, layerwise VLM fusion, state as action token 0,
# state noise 0.05) but no state dropout, no WM goals (GT subgoal p=0.25 / real future frame), task text only.
# PSIX_ACTION_HEADER: posttrain ckpt split by scripts/export_psix_ckpt.py --head-only; empty -> expert from scratch.
#
# Usage:
#   ./scripts/train/psix/finetune-sonic-psix.sh [MASTER_ADDR] [MASTER_PORT] [NODE_RANK] [NNODES]
set -e

source "${PSI_VENV:-$([ -d /workspace/.venv-psi ] && echo /workspace/.venv-psi || echo .venv-psi)}/bin/activate"
[ -w "$HOME" ] || export HOME=/mnt/beegfs/scratch/$USER
ulimit -n 65535

export OMP_NUM_THREADS=16
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

MASTER_ADDR=${MASTER_ADDR:-${1:-127.0.0.1}}
MASTER_PORT=${MASTER_PORT:-${2:-29500}}
NODE_RANK=${NODE_RANK:-${3:-0}}
NNODES=${NNODES:-${4:-1}}
NPROC_PER_NODE=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

FINETUNE_DATA=${FINETUNE_DATA:-$PSI_HOME/data/lerobot_humanoid/pnp_steering}
TRAIN_DATA=$FINETUNE_DATA/train
VAL_DATA=$FINETUNE_DATA/val
# frozen VLM (same bundle the posttrain started from) + posttrain action header
PSIX_CKPT=${PSIX_CKPT:-$PSI_HOME/cache/checkpoints/psi0.1/pre.fast.humanoid.2610280911.ckpt100k}
PSIX_ACTION_HEADER=${PSIX_ACTION_HEADER-$PSI_HOME/cache/checkpoints/psi0.1/postpre.humanoid.2611031516.ckpt100k}

# No neck: in --data.dataset-paths, --data.val-dataset-paths and the repack / field options below, use
# psix_g1_sonic / psix-g1-sonic instead of psix_g1_sonic_neck / psix-g1-sonic-neck, and drop action.neck
# from the action key. State and action stay padded to 45 / 80; the neck dims are left out of the loss.
args="finetune_real_psix_config \
--seed=292285 \
--exp=finetune-sonic-psix \
--timestamp=${TIMESTAMP:-$(date +"%y%m%d%H%M")} \
--train.name=psix_finetune \
--train.run-tag=${RUN_TAG:-sonic-neck} \
--train.data-parallel=ddp \
--train.mixed-precision=bf16 \
--train.train-batch-size=32 \
--train.resume-from-checkpoint=latest \
--train.max-checkpoints-to-keep=5 \
--train.gradient-accumulation-steps=1 \
--train.learning-rate=1e-4 \
--train.max-training-steps=20000 \
--train.warmup-ratio=None \
--train.warmup-steps=1000 \
--train.checkpointing-steps=5000 \
--train.validation-steps=2500 \
--train.val-num-batches=10 \
--train.max-grad-norm=1.0 \
--train.lr-scheduler-type=cosine \
--train.lr-scheduler-kwargs.betas 0.95 0.999 \
--train.lr-scheduler-kwargs.weight_decay=1e-6 \
--train.lr-scheduler-kwargs.eps=1e-8 \
--log.report-to=wandb \
--wandb.project=psix \
--data.num-workers=8 \
--data.dataset-paths psix_g1_sonic_neck:$TRAIN_DATA \
--data.val-dataset-paths psix_g1_sonic_neck:$VAL_DATA \
--data.transform.repack.psix-g1-sonic-neck.action-key action.hand_joints action.body_token_v1_1 action.neck \
--data.transform.repack.pad-action-dim=80 \
--data.transform.repack.pad-state-dim=45 \
--data.transform.repack.psix-g1-sonic-neck.subgoal-prob=1.0 \
--data.transform.repack.psix-g1-sonic-neck.sample-from-gt-goal-prob=0.25 \
--data.transform.field.psix-g1-sonic-neck.state-noise-std=0.05 \
--data.transform.model.img-aug \
--data.transform.model.resize.size 270 480 \
--data.transform.model.center_crop.size 270 480 \
--model.model-name-or-path=$PSIX_CKPT \
${PSIX_ACTION_HEADER:+--model.pretrained-action-header-path=$PSIX_ACTION_HEADER} \
--model.noise-scheduler=flow \
--model.action-chunk-size=30 \
--model.action-exec-horizon=30 \
--model.action-dim=80 \
--model.odim=45 \
--model.no-tune-vlm \
--model.qk-norm=rms_norm \
--model.num-blocks=12 \
--model.vlm-layer-indices 3 5 8 10 12 14 17 19 21 23 26 28 \
--model.state-as-action-token \
--model.state-drop-prob=0 \
--model.state-feature-dropout=0
"

torchrun --nnodes=$NNODES --node_rank=$NODE_RANK --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    --nproc_per_node=$NPROC_PER_NODE scripts/train.py ${args}
