#!/bin/bash
# psix RTC server (WebSocket /ws streaming + HTTP /act).
# Env:
#   CHECKPOINT_DIR   run directory (checkpoints/ckpt_N, run_config.json, argv.txt, <tag>_norm_stats.json)
#   CHECKPOINT_STEP  checkpoint step, default latest
#   RTC_MODE         auto (default: train on an --model.rtc checkpoint, else test_time) | train | test_time | off
#   ACTION_EXEC_HORIZON  rows executed per chunk before replanning (default 30 = the full chunk-30 checkpoints)
#   MIN_EXEC_HORIZON     ticks consumed before the next RTC inference starts (default 15)
source "${PSI_VENV:-$([ -d /workspace/.venv-psi ] && echo /workspace/.venv-psi || echo .venv-psi)}/bin/activate"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
CHECKPOINT_DIR=${CHECKPOINT_DIR:-$PSI_HOME/cache/checkpoints/psi0.1/finetune.pnp_steering.2611260902.ckpt20k}

serve_psix \
    --host 0.0.0.0 \
    --port 8014 \
    --rtc \
    --rtc-mode "${RTC_MODE:-auto}" \
    --action-exec-horizon "${ACTION_EXEC_HORIZON:-30}" \
    --min-exec-horizon "${MIN_EXEC_HORIZON:-15}" \
    --num-inference-steps 8 \
    --run-dir "$CHECKPOINT_DIR" \
    --ckpt-step "${CHECKPOINT_STEP:-latest}"
