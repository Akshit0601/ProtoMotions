#!/bin/bash
# The navigator's cluster job: install, restore, run one MODE, upload. Runs from
# the repository root inside the pod; navigator-train.yaml sets the variables.
#
#   MODE=check   scripts/check_teacher.py run: the gate before training
#   MODE=train   train $EXPERIMENT for $ITERATIONS iterations, resuming if it exists
#   MODE=eval    scripts/eval_navigator.py on $EXPERIMENT's checkpoint
#   MODE=setup   install only, to test this script
#
# The pod's disk is lost with the pod. Everything worth keeping is copied to
# s3:$BUCKET, during training every $SYNC_SECONDS.
set -euo pipefail

MODE="${MODE:?check, train or eval}"
SYNC_SECONDS="${SYNC_SECONDS:-600}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
CLIP=data/motion_for_trackers/g1_random_subset_tiny.pt
METATRON=data/pretrained_models/metatron/G1/inference_last.ckpt

# ------------------------------------------------------------------ install
# Into the pod's own disk: NRP forbids pip installs on shared volumes.
export VIRTUAL_ENV=/opt/venv PATH="/opt/venv/bin:$PATH" UV_LINK_MODE=copy
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
uv venv -q --seed --python 3.11 "$VIRTUAL_ENV"
# The version the code was tested with; the rest is pinned by the requirements.
uv pip install -q torch==2.14.1 --index-url "$TORCH_INDEX"
uv pip install -q -r requirements_newton.txt tensorboard
uv pip install -q -e . --no-deps
python -c "import newton, torch; print('torch', torch.__version__, 'GPU', torch.cuda.is_available())"
if [ "$MODE" = setup ]; then exit 0; fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# ------------------------------------------------------------------ storage
: "${BUCKET:?}" "${AWS_ACCESS_KEY_ID:?}" "${AWS_SECRET_ACCESS_KEY:?}"
export RCLONE_CONFIG_S3_TYPE=s3 RCLONE_CONFIG_S3_PROVIDER=Ceph RCLONE_CONFIG_S3_ENV_AUTH=true
export RCLONE_CONFIG_S3_ENDPOINT="${S3_ENDPOINT:-http://rook-ceph-rgw-nautiluss3.rook}"
export RCLONE_CONFIG_S3_NO_CHECK_BUCKET=true # never create one by a typo
rclone lsf --max-depth 1 "s3:$BUCKET" > /dev/null || {
    echo "Cannot read bucket $BUCKET: check its name and the keys" >&2; exit 1; }

python scripts/download_metatron.py

# --------------------------------------------------------------------- run
if [ "$MODE" = check ]; then
    status=0
    python scripts/check_teacher.py run --num-envs "${NUM_ENVS:-250}" \
        --output output/check || status=$?
    rclone copy output/check "s3:$BUCKET/teacher_check"
    # A failed gate is a result, not a crash to retry: its last plot exists.
    [ -f output/check/recovery/teacher/worst.png ] || exit 1
    [ "$status" = 0 ] && echo "TEACHER CHECK PASSED" || echo "TEACHER CHECK FAILED: do not train"
    exit 0
fi

EXPERIMENT="${EXPERIMENT:?}"
RUN="results/$EXPERIMENT"
REMOTE="s3:$BUCKET/results/$EXPERIMENT"
# Listing from the bucket's root tells "nothing saved yet" (no output) from a failed
# connection (an error, which must not start the run over).
saved=$(rclone lsf -R --files-only --include "/results/$EXPERIMENT/last.ckpt" "s3:$BUCKET")
if [ -n "$saved" ]; then
    rclone copy "$REMOTE" "$RUN" --exclude "epoch_*.ckpt"
    echo "Restored $REMOTE"
fi

if [ "$MODE" = eval ]; then
    [ -f "$RUN/last.ckpt" ] || { echo "No $REMOTE/last.ckpt" >&2; exit 1; }
    python scripts/eval_navigator.py --checkpoint "$RUN/last.ckpt" \
        --num-envs "${NUM_ENVS:-250}" --output output/eval
    rclone copy output/eval "s3:$BUCKET/eval/$EXPERIMENT"
    exit 0
fi

[ "$MODE" = train ] || { echo "Unknown MODE $MODE" >&2; exit 1; }

upload() {
    # rclone refuses a file that changes while it is read; the next round gets it.
    cp -f lepton_train.log "$RUN/" 2> /dev/null || true
    rclone move "$RUN" "$REMOTE" --include "epoch_*.ckpt" "$@" || true
    rclone copy "$RUN" "$REMOTE" --exclude "epoch_*.ckpt" --exclude "__pycache__/**" "$@"
}

WANDB=()
if [ -n "${WANDB_API_KEY:-}" ]; then WANDB=(--use-wandb); fi

# Restarts training after a crash or hang and stops on a repeated error.
bash scripts/cluster/lepton_train_loop.sh python newton "$EXPERIMENT" "$PWD" 20 \
    --robot-name g1 --simulator newton --headless \
    --experiment-path examples/experiments/metatron/g1_navigator.py \
    --experiment-name "$EXPERIMENT" --motion-file "$CLIP" \
    --checkpoint "$METATRON" --expert-model-path "$METATRON" \
    --num-envs "${NUM_ENVS:?}" --batch-size "${BATCH_SIZE:?}" \
    --training-max-iterations "${ITERATIONS:?}" "${WANDB[@]}" &
training=$!
# Kubernetes sends TERM before it removes the pod: save what there is.
trap 'echo "Stopping: last upload"; upload || true; exit 143' TERM INT

next=$((SECONDS + SYNC_SECONDS))
while kill -0 "$training" 2> /dev/null; do
    if [ "$SECONDS" -ge "$next" ]; then
        upload --min-age 10s || echo "Upload failed; trying again later" >&2
        next=$((SECONDS + SYNC_SECONDS))
    fi
    # `wait` on a timer, not a plain sleep, so that TERM is handled at once.
    sleep 10 & wait $! || true
done
status=0
wait "$training" || status=$?
upload
echo "Training ended with status $status; results are in $BUCKET/results/$EXPERIMENT"
exit "$status"
