#!/bin/bash
# Fine-tune the released subtask predictor on your domain: your data (`my_robot` in
# src/psi/config/train/finetune_psix_hlp_robot_config.py) at 20% of the draws, the humanoid data for the rest,
# 1000 steps at a quarter of the base learning rate, vision encoder frozen. Every other setting is the base
# run's (finetune-psix-hlp-base.sh): only what differs from the config defaults is set here, the rest is in
# src/psi/config/{data,transform,model}_psix_hlp.py and train/psix_hlp_train_config.py.
#   BASE_MODEL=<released run>/checkpoints/ckpt_6000 \
#       bash scripts/train/psix/finetune-psix-hlp-robot.sh [experiment] [--extra.args ...]

set -e

source .venv-psi/bin/activate
python src/psi/data_assets.py

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
NPROC_PER_NODE=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)

: "${BASE_MODEL:?set BASE_MODEL to the released checkpoints/ckpt_6000}"
EXP="${1:-psix-hlp-robot}"

args=(
    finetune_psix_hlp_robot_config

    --seed=292285
    --exp="$EXP"
    --timestamp="${TIMESTAMP:-$(date +"%y%m%d%H%M")}"

    --train.train-batch-size=32
    --train.val-batch-size=32
    --train.learning-rate=5e-6
    --train.lr-scheduler-type=cosine
    --train.lr-scheduler-kwargs.weight_decay=1e-6
    --train.warmup-steps=None  # None: a warmup of the default warmup-ratio (5%) of the steps; 0 would be none
    --train.max-training-steps=1000
    --train.max-grad-norm=1.0
    --train.skip-resumed-steps
    --train.resume-from-checkpoint=latest
    --train.checkpointing-steps=250
    --train.validation-steps=250
    --train.val-num-batches=8
    --train.generate-eval-steps=250  # the generation eval, at every validation

    --log.report-to=wandb
    --model.model-name-or-path="$BASE_MODEL"
    --model.no-tune-vision-tower
)

torchrun --nnodes="${NNODES:-1}" --node_rank="${NODE_RANK:-0}" \
    --master_addr="${MASTER_ADDR:-127.0.0.1}" --master_port="${MASTER_PORT:-29500}" \
    --nproc_per_node="$NPROC_PER_NODE" scripts/train.py \
    "${args[@]}" "${@:2}"
