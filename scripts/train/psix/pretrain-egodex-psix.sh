#!/bin/bash
# Stage 1: Qwen3-VL + FAST tokens on EgoDex relative eepose (10Hz x up to 40 steps, variable horizon).
# Prompt = [current frame] "Task: ..." [goal frame 1-4 s ahead]; stats/tokenizer from
# scripts/data/calc_egodex_stats.py --relative and scripts/fast_psix.py.
#
# Usage:
#   ./scripts/train/psix/pretrain-egodex-psix.sh [MASTER_ADDR] [MASTER_PORT] [NODE_RANK] [NNODES]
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

DATA_ROOT=${PSI_DATA_ROOT:-/mnt/beegfs/datasets/psix/lerobot}

args="pretrain_psix_fast_config \
model.action-tokenizer:fast \
--seed=7 \
--exp=pre-egodex-psix \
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
--data.dataset-paths egodex_psix:$DATA_ROOT/egodex \
--data.val-dataset-paths egodex_psix:$DATA_ROOT/egodex_test \
--data.chunk-size=40 \
--data.transform.repack.egodex-psix.action-chunk-size=41 \
--data.transform.repack.egodex-psix.action-stride=3 \
--data.transform.repack.egodex-psix.variable-horizon \
--data.transform.repack.egodex-psix.subgoal-prob=1.0 \
--data.transform.repack.egodex-psix.sample-from-gt-goal-prob=0.0 \
--data.transform.repack.egodex-psix.future-horizon-min=30 \
--data.transform.repack.egodex-psix.future-horizon-max=121 \
--data.transform.repack.egodex-psix.val-future-horizon=72 \
--data.transform.field.egodex-psix.stat-path=assets/stats/egodex_stat_all_10hz_40.json \
--data.transform.model.resize.size 270 480 \
--data.transform.model.center_crop.size 270 480 \
--model.model_name_or_path=Qwen/Qwen3-VL-2B-Instruct \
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
