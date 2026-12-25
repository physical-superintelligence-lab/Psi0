#!/bin/bash
# Train the base subtask predictor (Qwen3-VL-4B) on the subtask-annotated psix_lerobot datasets, people and
# robots.
#   bash scripts/train/psix/finetune-psix-hlp-base.sh [experiment] [--extra.args ...]
# Only what differs from the config defaults is set here. Every other setting, with what it means, is a field of
# src/psi/config/{data,transform,model}_psix_hlp.py or train/psix_hlp_train_config.py, and can be overridden
# here like any other, e.g. --data.sources.he_g1.weight 30.

set -e

source .venv-psi/bin/activate
python src/psi/data_assets.py

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
NPROC_PER_NODE=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)

BASE_MODEL="${BASE_MODEL:-.data/models/Qwen3-VL-4B-Instruct}"
EXP="${1:-psix-hlp}"

args=(
    finetune_psix_hlp_base_config

    --seed=292285
    --exp="$EXP"
    --timestamp="${TIMESTAMP:-$(date +"%y%m%d%H%M")}"

    --train.train-batch-size=32  # per GPU; 8 x 32 = 256. 64 with the vision encoder trained overflows an 80 GB GPU
    --train.val-batch-size=32
    --train.learning-rate=2e-5
    --train.lr-scheduler-type=cosine
    --train.lr-scheduler-kwargs.weight_decay=1e-6
    --train.warmup-steps=None  # None: a warmup of the default warmup-ratio (5%) of the steps; 0 would be none
    --train.max-training-steps=6000
    --train.max-grad-norm=1.0
    --train.skip-resumed-steps
    --train.resume-from-checkpoint=latest
    --train.checkpointing-steps=1000
    --train.validation-steps=500
    --train.val-num-batches=8

    --log.report-to=wandb
    --model.model-name-or-path="$BASE_MODEL"
)

torchrun --nnodes="${NNODES:-1}" --node_rank="${NODE_RANK:-0}" \
    --master_addr="${MASTER_ADDR:-127.0.0.1}" --master_port="${MASTER_PORT:-29500}" \
    --nproc_per_node="$NPROC_PER_NODE" scripts/train.py \
    "${args[@]}" "${@:2}"
