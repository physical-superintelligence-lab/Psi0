#!/bin/bash
# psi0 single-task finetune on a SIMPLE SONIC whole-body (rsi/render_wbc) dataset, e.g.
# G1WholebodyLocoPnpBananaSonic-v0 (LeRobot v2.1, 50 fps, 360x640 ego_view, one task).
#   action           (78) = [body_token(64) | left_hand(7) | right_hand(7)]  (used as-is)
#   observation.state(43) = G1 wholebody joint positions
# Model/optimizer recipe follows finetune-sonic-simple-psi0.sh (6-block psi0 header, frozen
# VLM, no FiLM / combined-temb / RTC, 78-D action, 43-D state, min/max "bounds" norm), plus
# the robustness augmentations of finetune-simple-decoupled-wbc.sh:
#   state drop -> learned null token (proprio state as action token 0), state temporal jitter
#   (repack), Gaussian state noise on the normalized state (field), view-aug crop (model).
#   The state/null tokens are not in the psi0 warm start and start fresh.
#
# Split first, like the cosmos banana run (hold out source episode 7; stats from train only,
# written to both splits so val is normalized in the training space):
#   python scripts/data/split_lerobot_dataset.py \
#       /hfm/data/simple/rsi/render_wbc/G1WholebodyLocoPnpBananaSonic-v0 \
#       --val-episodes 7 --stats-psi0 action observation.state
#   -> <task>-train (14 eps, 13107 frames), <task>-val (ep 7, 901 frames)
# Run:
#
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train/psi0/finetune-simple-sonic-wbc.sh [TASK] [exp]
#
# Env: ROOT_DIR, MAX_STEPS, BATCH_SIZE (per GPU), MASTER_PORT, TS (resume run dir suffix), DRY_RUN.
#   Robustness knobs: STATE_DROP_PROB STATE_JITTER STATE_JITTER_PROB STATE_NOISE_STD
#                     VIEW_AUG_MIN_SCALE VIEW_AUG_PROB (0 disables the drop/jitter/noise ones)

TORCHRUN_PID=
PYTHON_BIN=
CLEANUP_RUNNING=0

cleanup() {
    if [ "$CLEANUP_RUNNING" -eq 1 ]; then return; fi
    CLEANUP_RUNNING=1
    echo "Interrupted - stopping torchrun and worker processes..."
    trap - INT TERM
    if [ -n "$TORCHRUN_PID" ] && kill -0 "$TORCHRUN_PID" 2>/dev/null; then
        kill -TERM "$TORCHRUN_PID" 2>/dev/null || true
    fi
    if [ -n "$TORCHRUN_PID" ]; then
        wait "$TORCHRUN_PID" 2>/dev/null || true
    fi
    if [ -n "$TORCHRUN_PID" ] && kill -0 "$TORCHRUN_PID" 2>/dev/null; then
        kill -KILL "$TORCHRUN_PID" 2>/dev/null || true
    fi
}
trap cleanup INT TERM

# When run directly on the host (not via sbatch), resolve to project root.
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
fi

source "${PSI_VENV:-$([ -d /workspace/.venv-psi ] && echo /workspace/.venv-psi || echo .venv-psi)}/bin/activate"
PYTHON_BIN=$(readlink -f "$(command -v python3)")

: "${OMP_NUM_THREADS:=32}"
export OMP_NUM_THREADS
# .env sets CUDA_LAUNCH_BLOCKING=true for debugging; it serialises every kernel launch.
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-0}"
[ "$CUDA_LAUNCH_BLOCKING" = "true" ] && export CUDA_LAUNCH_BLOCKING=0

NPROC_PER_NODE=$(echo "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" | tr ',' '\n' | wc -l)
ulimit -n 65535
echo "Training with $NPROC_PER_NODE GPUs"

TASK="${1:-G1WholebodyLocoPnpBananaSonic-v0}"
export exp="${2:-psi0-sonic-wbc}"
ROOT_DIR="${ROOT_DIR:-/hfm/data/simple/rsi/render_wbc}"
MAX_STEPS="${MAX_STEPS:-20000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
TS="${TS:-}"   # %y%m%d%H%M run-dir suffix; empty -> fresh run
# Train-only stats (the split writes the same file into -val).
STAT_PATH="$ROOT_DIR/$TASK-train/meta/stats_psi0.json"

for split in train val; do
    for f in meta/info.json meta/stats_psi0.json meta/episodes.jsonl; do
        [ -s "$ROOT_DIR/$TASK-$split/$f" ] || { echo "FATAL: missing $ROOT_DIR/$TASK-$split/$f (run the split, see header)" >&2; exit 1; }
    done
done

echo "Dataset: $ROOT_DIR/$TASK-{train,val}"
echo "Experiment name: $exp-$TASK"

# --- robustness knobs (same defaults as finetune-simple-decoupled-wbc.sh) ---------------
STATE_DROP_PROB="${STATE_DROP_PROB:-0.1}"     # per-sample state drop -> learned null token; 0 disables
STATE_JITTER="${STATE_JITTER:-10}"            # frames (50 fps here: +-0.2s); 0 disables
STATE_JITTER_PROB="${STATE_JITTER_PROB:-0.5}"
STATE_NOISE_STD="${STATE_NOISE_STD:-0.05}"    # in normalized [-1,1] units; 0 disables
VIEW_AUG_MIN_SCALE="${VIEW_AUG_MIN_SCALE:-0.85}"
VIEW_AUG_PROB="${VIEW_AUG_PROB:-1.0}"
echo "State aug: drop=${STATE_DROP_PROB} (learned null token) jitter=+-${STATE_JITTER}f p=${STATE_JITTER_PROB} noise=${STATE_NOISE_STD}; view aug: min_scale=${VIEW_AUG_MIN_SCALE} p=${VIEW_AUG_PROB}"

NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}

args="
finetune_sonic_psi0_config \
--seed=292285 \
--exp=$exp-$TASK \
${TS:+--timestamp=$TS --train.resume_from_checkpoint=latest} \
--train.name=finetune \
--train.data_parallel=ddp \
--train.mixed_precision=bf16 \
--train.train_batch_size=$BATCH_SIZE \
--train.max_checkpoints_to_keep=5 \
--train.gradient_accumulation_steps=1 \
--train.learning_rate=1e-4 \
--train.max_training_steps=$MAX_STEPS \
--train.warmup_ratio=None \
--train.warmup_steps=1000 \
--train.checkpointing_steps=5000 \
--train.validation_steps=500 \
--train.val_num_batches=-1 \
--train.val_batch_size=$BATCH_SIZE \
--train.max_grad_norm=1.0 \
--train.lr_scheduler_type=cosine \
--train.lr_scheduler_kwargs.weight_decay=1e-6 \
--train.lr_scheduler_kwargs.betas 0.95 0.999 \
--log.report_to=wandb \
--data.root_dir=$ROOT_DIR \
--data.train-repo-ids=$TASK-train \
--data.val-repo-ids=$TASK-val \
--data.transform.repack.dataset-name=sonic-wbc \
--data.transform.repack.image-keys observation.images.ego_view \
--data.transform.repack.state-keys observation.state \
--data.transform.repack.action-keys action \
--data.transform.repack.instruction-key=task \
--data.transform.repack.pad-action-dim=78 \
--data.transform.repack.pad-state-dim=43 \
--data.transform.repack.state-temporal-jitter=$STATE_JITTER \
--data.transform.repack.state-temporal-jitter-prob=$STATE_JITTER_PROB \
--data.transform.field.stat-path=$STAT_PATH \
--data.transform.field.stat-action-keys action \
--data.transform.field.stat-state-keys observation.state \
--data.transform.field.action_norm_type=bounds \
--data.transform.field.normalize-state \
--data.transform.field.state-noise-std=$STATE_NOISE_STD \
--data.transform.field.pad-action-dim=78 \
--data.transform.field.pad-state-dim=43 \
--data.transform.model.img-aug \
--data.transform.model.view-aug \
--data.transform.model.view-aug-min-scale=$VIEW_AUG_MIN_SCALE \
--data.transform.model.view-aug-prob=$VIEW_AUG_PROB \
--data.transform.model.resize.size 180 320 \
--data.transform.model.center_crop.size 180 320 \
--model.model_name_or_path=cache/checkpoints/psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k \
--model.pretrained-action-header-path=cache/checkpoints/psi0/postpre.1by1.pad36.2601131206.ckpt.he30k \
--model.noise-scheduler=flow \
--model.train-diffusion-steps=1000 \
--model.n_conditions=0 \
--model.action-chunk-size=30 \
--model.action-dim=78 \
--model.action-exec-horizon=30 \
--model.observation-horizon=1 \
--model.odim=43 \
--model.view_feature_dim=2048 \
--model.no-tune-vlm \
--model.no-use_film \
--model.no-combined_temb \
--model.state-drop-prob=$STATE_DROP_PROB \
--model.state-as-action-token \
--model.state-null-token \
--model.no-rtc \
--model.max-delay=8
"

cat <<EOF2
Running:
torchrun \\
  --nnodes=$NNODES \\
  --nproc_per_node=$NPROC_PER_NODE \\
  --node_rank=$NODE_RANK \\
  --master_addr=$MASTER_ADDR \\
  --master_port=$MASTER_PORT \\
  scripts/train.py \\
EOF2
printf '  %s \\\n' ${args} | sed '$ s/ \\$//'
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN set - not launching torchrun"
    exit 0
fi

torchrun \
    --nnodes=$NNODES \
    --nproc_per_node=$NPROC_PER_NODE \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    scripts/train.py \
    ${args} &

TORCHRUN_PID=$!
wait "$TORCHRUN_PID"
