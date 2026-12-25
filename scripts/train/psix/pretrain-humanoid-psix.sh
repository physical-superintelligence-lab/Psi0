#!/bin/bash
# Stage 2: continue the EgoDex psix pretrain on the humanoid teleop packs (g1_sonic / h1_sonic / g1_sonic_neck:
# HE, Unifolm, psi0 and zmsonic teleop), same 48D relative eepose / egodex stats / FAST tokenizer. Three-finger (Dex3)
# hands carry zero ring/little fingertips. adaptive_resize picks the 480x270 (neck pack) or 320x240 canvas per sample.
# Prompt adds the subtask with p=0.5; goal = GT subgoal (p=0.25) or a future frame, read from the WM track with p=0.4.
#
# Usage:
#   ./scripts/train/psix/pretrain-humanoid-psix.sh [MASTER_ADDR] [MASTER_PORT] [NODE_RANK] [NNODES]
set -e

source "${PSI_VENV:-$([ -d /workspace/.venv-psi ] && echo /workspace/.venv-psi || echo .venv-psi)}/bin/activate"
[ -w "$HOME" ] || export HOME=/mnt/beegfs/scratch/$USER

export OMP_NUM_THREADS=16
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

MASTER_ADDR=${MASTER_ADDR:-${1:-127.0.0.1}}
MASTER_PORT=${MASTER_PORT:-${2:-29500}}
NODE_RANK=${NODE_RANK:-${3:-0}}
NNODES=${NNODES:-${4:-1}}
NPROC_PER_NODE=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

DATA_ROOT=${PSI_DATA_ROOT:-/mnt/beegfs/datasets/psix/lerobot_humanoid}
# stage-1 checkpoint (run dir/checkpoints/ckpt_N exported as an HF bundle)
VLM_INIT=${VLM_INIT:-/mnt/beegfs/shared/checkpoints/psix/pre.fast.egodex-psix}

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

GOAL_ARGS=""
for tag in psix-g1-sonic psix-h1-sonic psix-g1-sonic-neck; do
    GOAL_ARGS="$GOAL_ARGS \
--data.transform.repack.$tag.action-chunk-size=41 \
--data.transform.repack.$tag.action-stride=3 \
--data.transform.repack.$tag.variable-horizon \
--data.transform.repack.$tag.subgoal-prob=1.0 \
--data.transform.repack.$tag.sample-from-gt-goal-prob=0.25 \
--data.transform.repack.$tag.future-horizon-min=30 \
--data.transform.repack.$tag.future-horizon-max=121 \
--data.transform.repack.$tag.val-future-horizon=72 \
--data.transform.repack.$tag.wm-goal-video-key=video.egocentric_wm \
--data.transform.repack.$tag.wm-source-prob=0.4 \
--data.transform.field.$tag.stat-path=assets/stats/egodex_stat_all_10hz_40.json"
done

args="pretrain_psix_fast_config \
model.action-tokenizer:fast \
--seed=7 \
--exp=pre-humanoid-psix \
--timestamp=${TIMESTAMP:-$(date +"%y%m%d%H%M")} \
--train.name=psix_pretrain \
--train.data_parallel=deepspeed \
--train.deepspeed_config=${DEEPSPEED_CONFIG:-scripts/deepspeed/zero3.json} \
--train.mixed_precision=bf16 \
--train.train_batch_size=16 \
--train.resume_from_checkpoint=latest \
--train.max_checkpoints_to_keep=5 \
--train.gradient_accumulation_steps=2 \
--train.learning_rate=1e-4 \
--train.max_training_steps=1000000 \
--train.warmup_ratio=None \
--train.warmup_steps=0 \
--train.checkpointing_steps=5000 \
--train.validation_steps=5000 \
--train.val_num_batches=10 \
--train.max_grad_norm=1.0 \
--train.lr_scheduler_type=constant \
--train.lr_scheduler_kwargs.betas 0.9 0.999 \
--train.lr_scheduler_kwargs.weight_decay=0.0 \
--train.lr_scheduler_kwargs.eps=1e-8 \
--log.report_to=wandb \
--wandb.project=psix \
--data.num-workers=8 \
--data.dataset-paths ${TRAIN_DATASETS[@]} \
--data.dataset-weights ${TRAIN_WEIGHTS[@]} \
--data.val-dataset-paths ${VAL_DATASETS[@]} \
--data.chunk-size=40 \
$GOAL_ARGS \
--data.transform.model.adaptive-resize \
--data.transform.model.use-subtask-text \
--data.transform.model.drop-subtask-text-prob=0.5 \
--model.model_name_or_path=$VLM_INIT \
--model.action_tokenizer.bins=2048 \
--model.action_tokenizer.pretrained_checkpoint=src/fast/egodex-rel-10w-40x48-v2048-s10 \
--model.tune-mm-llm \
--model.tune-mm-vision \
--model.tune-mm-mlp \
--model.mm_projector_lr=1e-5 \
--model.vision_tower_lr=1e-5
"

torchrun --nnodes=$NNODES --node_rank=$NODE_RANK --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    --nproc_per_node=$NPROC_PER_NODE scripts/train.py ${args}
