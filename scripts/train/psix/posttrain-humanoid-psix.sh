#!/bin/bash
# Posttrain the psix action expert (12-block MMDiT, layerwise VLM fusion, state as action token 0,
# state dropout 0.5 + state noise 0.05) on humanoid teleop + sonic real-robot packs, VLM frozen.
# Packs with and without a neck DoF mix via pad_action_dim=80 / pad_state_dim=45 (padded dims are masked);
# adaptive_resize picks the 480x270 or 320x240 canvas per sample. Goal image = GT subgoal (p=0.25) or a
# future frame, read from the WM track with p=0.6; subtask text dropped with p=0.5 when a goal is present.
#
# Usage:
#   ./scripts/train/psix/posttrain-humanoid-psix.sh [MASTER_ADDR] [MASTER_PORT] [NODE_RANK] [NNODES]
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

DATA_ROOT=${PSI_DATA_ROOT:-/mnt/beegfs/datasets/psix/lerobot_humanoid}
# stage-2 pretrain checkpoint (pretrain-humanoid-psix.sh) exported as an HF bundle
PSIX_CKPT=${PSIX_CKPT:-/mnt/beegfs/shared/checkpoints/psix/pre.fast.humanoid-psix}

TRAIN_DATASETS=(
    psix_g1_sonic:$DATA_ROOT/g1_sonic/train
    psix_h1_sonic:$DATA_ROOT/h1_sonic/train
    psix_g1_sonic_neck:$DATA_ROOT/g1_sonic_neck/train
)
VAL_DATASETS=(
    psix_g1_sonic:$DATA_ROOT/g1_sonic/val
    psix_h1_sonic:$DATA_ROOT/h1_sonic/val
    psix_g1_sonic_neck:$DATA_ROOT/g1_sonic_neck/val
)
# sample packs in proportion to their frame counts
TRAIN_WEIGHTS=()
for ds in "${TRAIN_DATASETS[@]}"; do
    TRAIN_WEIGHTS+=($(python -c "import json,sys; print(json.load(open(sys.argv[1]+'/meta/info.json'))['total_frames'])" "${ds#*:}"))
done

TAG_ARGS=""
for tag in psix-g1-sonic psix-h1-sonic psix-g1-sonic-neck; do
    TAG_ARGS="$TAG_ARGS \
--data.transform.repack.$tag.subgoal-prob=1.0 \
--data.transform.repack.$tag.sample-from-gt-goal-prob=0.25 \
--data.transform.repack.$tag.wm-goal-video-key=video.egocentric_wm \
--data.transform.repack.$tag.wm-source-prob=0.6 \
--data.transform.field.$tag.state-noise-std=0.05"
done

args="finetune_real_psix_config \
--seed=292285 \
--exp=posttrain-humanoid-psix \
--timestamp=${TIMESTAMP:-$(date +"%y%m%d%H%M")} \
--train.name=psix_posttrain \
--train.run-tag=humanoid \
--train.data-parallel=ddp \
--train.mixed-precision=bf16 \
--train.train-batch-size=32 \
--train.resume-from-checkpoint=latest \
--train.max-checkpoints-to-keep=5 \
--train.gradient-accumulation-steps=1 \
--train.learning-rate=1e-4 \
--train.max-training-steps=100000 \
--train.warmup-ratio=None \
--train.warmup-steps=1000 \
--train.checkpointing-steps=5000 \
--train.validation-steps=5000 \
--train.val-num-batches=10 \
--train.max-grad-norm=1.0 \
--train.lr-scheduler-type=cosine \
--train.lr-scheduler-kwargs.betas 0.95 0.999 \
--train.lr-scheduler-kwargs.weight_decay=1e-6 \
--train.lr-scheduler-kwargs.eps=1e-8 \
--log.report-to=wandb \
--wandb.project=psix \
--data.num-workers=8 \
--data.dataset-paths ${TRAIN_DATASETS[@]} \
--data.dataset-weights ${TRAIN_WEIGHTS[@]} \
--data.val-dataset-paths ${VAL_DATASETS[@]} \
--data.transform.repack.psix-g1-sonic.action-key action.hand_joints action.body_token_v1_1 \
--data.transform.repack.psix-h1-sonic.action-key action.hand_joints action.body_token_v1_1 \
--data.transform.repack.psix-g1-sonic-neck.action-key action.hand_joints action.body_token_v1_1 action.neck \
--data.transform.repack.pad-action-dim=80 \
--data.transform.repack.pad-state-dim=45 \
$TAG_ARGS \
--data.transform.model.img-aug \
--data.transform.model.adaptive-resize \
--data.transform.model.use-subtask-text \
--data.transform.model.drop-subtask-text-prob=0.5 \
--model.model-name-or-path=$PSIX_CKPT \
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
--model.state-drop-prob=0.5 \
--model.state-feature-dropout=0
"

torchrun --nnodes=$NNODES --node_rank=$NODE_RANK --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    --nproc_per_node=$NPROC_PER_NODE scripts/train.py ${args}
