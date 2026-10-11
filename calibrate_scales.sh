#!/usr/bin/env bash
# =============================================================================
#  calibrate_scales.sh -- measure s_i, the per-teacher divisor
# =============================================================================
#
#   bash calibrate_scales.sh --dry      # print the command, run nothing
#   bash calibrate_scales.sh            # ~20 min on 8 GPUs, 8 steps
#
# 🔴🔴 YOU ALMOST CERTAINLY DO NOT NEED TO RUN THIS.
#   config/scales.json already holds the calibration this repository trains with,
#   measured by this script. The estimator's residual spread is 20-30% -- data
#   sampling noise, not estimator variance -- and s_i enters the weights
#   directly, so a fresh calibration produces a slightly DIFFERENT
#   configuration: rerun it only together with retraining. Run this
#   when you change the dataset, the response window or the candidate set. It
#   refuses to overwrite an existing file, on purpose.
#
# WHAT s_i IS
#   The per-teacher divisor in  w_{i,t} ∝ ( ||log p_T_i - log p_ref|| / s_i )^gamma.
#   Without it the weights would be dominated by whichever teacher happens to
#   have the largest displacement in absolute terms, which is a property of that
#   teacher's RL run and not of what the current token needs.
#
# 🔴 IT IS NOT A PROPERTY OF THE TEACHER
#   s_i is a property of (teacher x DATA DISTRIBUTION x max_response_length).
#
#   Across DOMAINS: a teacher's displacement is large on the prompts its own RL
#   run specialised it for and small elsewhere, so the three divisors depend on
#   the prompt mixture they are measured on. Reusing one prompt set's s_i on a
#   different mixture is wrong by more than the quantity being measured.
#
#   Across WINDOWS: s_i is a mean over RESPONSE TOKENS, and the IF signal is
#   front-loaded -- ||d_if|| is largest in the first few hundred tokens and
#   decays after that. A longer window therefore admits more tokens with a small
#   ||d_if|| and pulls s_if down. A 4096 calibration feeding an 8192 run is a
#   real bug, not a rounding issue.
#
#   So the output records BOTH the dataset and the window, and
#   train_trustmopd.sh asserts on both and refuses to start on a mismatch. A
#   copied scales.json cannot go unnoticed.
#
# WHY IT IS MEASURED ONCE AND SHARED, NOT PER RUN
#   `data.shuffle` is on and `data.seed` defaults to null, so without a pinned
#   seed every machine sees a different data order and would freeze a different
#   s_i. Calibrating once also removes the warmup window entirely, so every
#   training step uses the same s_i.
#
# WHY 8 STEPS
#   ~900k response tokens. Measured offline, the estimate stops improving past
#   about one step (the residual 20-30% is data sampling noise, not estimator
#   variance), so 8 buys margin against an unlucky draw rather than precision.
# =============================================================================
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

CALIB_STEPS="${CALIB_STEPS:-8}"
DATA_DIR="$ROOT/data"
MODELS_DIR="$ROOT/models"
OUT_JSON="${OUT_JSON:-$ROOT/config/scales.json}"
WORK_DIR="$ROOT/runs/_calibration"
LOG="$WORK_DIR/calibrate.log"

DRY=0
[[ "${1:-}" == "--dry" || "${1:-}" == "--dry-run" ]] && DRY=1

say() { echo "[calib] $*"; }

# ---------------------------------------------------------------------------
#  the same configuration the real run uses, so s_i is measured under the real
#  setup. These MUST match train_trustmopd.sh -- s_i measured at another window
#  or another micro-batch is not the s_i the run needs.
# ---------------------------------------------------------------------------
export WEIGHTING=delta_norm_pow
# gamma is irrelevant here: the tracker never applies it while accumulating, and
# this run freezes exactly at the last step. It is passed only because the
# trainer requires a positive value to select this code path at all.
export GAMMA=5
export TOP_K=128
export DATA_SEED=1234
export MAX_PROMPT_LENGTH=4096
export MAX_RESPONSE_LENGTH=8192
# One micro-batch row per 4096 response tokens, so the advantage tensor
# [micro_bsz, response_len, top_k] keeps the footprint that fits. Getting this
# wrong is not a slowdown: at 8192 with micro_bsz 8 the calibration dies with
# `Tried to allocate 26.46 GiB` inside loss.backward().
export MICRO_BSZ=4
export TRAIN_BATCH_SIZE=64
export MINI_BSZ=64
export N_RESPONSES=1
export GPUS=8
export NODES=1
export TOTAL_EPOCHS=1
export STEPS="$CALIB_STEPS"
# No checkpoints: this run exists to produce three numbers.
export SAVE_FREQ=-1

_MP="Open-MOPD-SmolLM3-3B"
export MODEL_PATH="$MODELS_DIR/$_MP-MixSFT"
export TEACHER_MODEL_PATHS="$MODELS_DIR/$_MP-RL-Math,$MODELS_DIR/$_MP-RL-Code,$MODELS_DIR/$_MP-RL-IF"
export TEACHER_DOMAINS="math,code,if"
export TEACHER_REF_PATH="${TEACHER_REF_PATH:-$MODEL_PATH}"
export TRAIN_FILE="$DATA_DIR/train.parquet"
export VAL_FILE="$DATA_DIR/train.parquet"
export OUTPUT_DIR="$WORK_DIR/run"
export PROJECT_NAME="TrustMOPD"
export EXPERIMENT_NAME="trustmopd-calibration-s${CALIB_STEPS}"
export RAY_ADDRESS="${RAY_ADDRESS_OVERRIDE:-local}"

# This is what makes the launcher omit dnorm_scales and add
# dnorm_warmup_steps -- see the long note at that branch. Supplying scales would
# freeze the tracker at step 0 and the run would write back its own input.
export CALIBRATE=1
unset DNORM_SCALES_CSV 2>/dev/null || true

# ---------------------------------------------------------------------------
#  preconditions
# ---------------------------------------------------------------------------
for p in "$DATA_DIR" "$MODELS_DIR"; do
    [[ -d "$p" ]] || { say "FATAL: $(basename "$p")/ is missing -- run setup_links.sh first"; exit 1; }
done
[[ -f "$TRAIN_FILE" ]] || { say "FATAL: no $TRAIN_FILE"; exit 1; }
[[ -f "$TEACHER_REF_PATH/config.json" ]] || { say "FATAL: no z_ref at $TEACHER_REF_PATH"; exit 1; }
case "$TEACHER_REF_PATH" in
    *MixSFT*) : ;;
    *) say "FATAL: TEACHER_REF_PATH is not a MixSFT checkpoint. ||teacher_i - ref||"
       say "  only measures RL displacement when ref is the shared pre-RL base."
       exit 1 ;;
esac

# The dataset name goes INTO the output, and train_trustmopd.sh asserts on it.
# It is read from the dataset's own manifest (`name`), never from a directory
# name: where the data lives is not part of what it is.
DATASET_NAME=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('name') or '')" \
               "$DATA_DIR/manifest.json" 2>/dev/null)
[[ -n "$DATASET_NAME" ]] || { say "FATAL: $DATA_DIR/manifest.json has no \`name\` field"; exit 1; }

# --- refuse to overwrite, rather than silently replace ---------------------
# If any run was already trained against the existing file, replacing it
# silently would make that run incomparable with everything that follows.
if [[ -f "$OUT_JSON" && "$DRY" == 0 ]]; then
    say "a calibration already exists at ${OUT_JSON#"$ROOT"/}:"
    python3 - "$OUT_JSON" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("        s_i     =", [round(x, 4) for x in d.get("scales", [])])
print("        dataset =", d.get("dataset"))
print("        window  =", d.get("max_response_length"))
print("        steps   =", d.get("calib_steps"))
PYEOF
    say "REFUSING to overwrite it."
    say "  Every run of this configuration must share ONE s_i, and a run may already exist"
    say "  that was trained against this file. Replacing it silently would make"
    say "  that run incomparable with the ones that follow."
    say "  If you really mean to recalibrate, move it aside by hand first:"
    say "    mv ${OUT_JSON#"$ROOT"/} ${OUT_JSON#"$ROOT"/}.bak"
    exit 1
fi

say "dataset  $DATASET_NAME"
say "window   $MAX_RESPONSE_LENGTH   steps $CALIB_STEPS   data.seed $DATA_SEED"
say "out      ${OUT_JSON#"$ROOT"/}"
say "log      ${LOG#"$ROOT"/}"

if (( DRY )); then
    say "--dry: the command that would run:"
    bash "$ROOT/mt_opd_launcher.sh" | sed 's/^/    /'
    exit 0
fi

# After the dry-run exit, so inspecting the command leaves no directories behind.
mkdir -p "$WORK_DIR" "$(dirname "$OUT_JSON")"

say "running ($CALIB_STEPS steps, ~20 min)"
bash "$ROOT/mt_opd_launcher.sh" --run > "$LOG" 2>&1
rc=$?

# ---------------------------------------------------------------------------
#  assert on what the trainer ACTUALLY ran
# ---------------------------------------------------------------------------
# Exporting a variable is not evidence that it arrived. Each of these guards a
# silent failure: the micro-batch an out-of-memory inside loss.backward(), the
# window and the dataset a calibration measured under a different setup than
# the one it is recorded as.
fail=0
_assert() {
    local what="$1" want="$2" pat="$3" got
    got=$(grep -ohE "$pat" "$LOG" 2>/dev/null | head -1 | cut -d= -f2)
    if [[ "$got" != "$want" ]]; then
        say "FATAL: $what is '${got:-<not found>}', wanted '$want'"
        fail=1
    else
        say "  ok  $what=$got"
    fi
}
if [[ -f "$LOG" ]]; then
    _assert "ppo_micro_batch_size_per_gpu" "$MICRO_BSZ" \
            "actor_rollout_ref\.actor\.ppo_micro_batch_size_per_gpu=[0-9]+"
    _assert "data.max_response_length" "$MAX_RESPONSE_LENGTH" \
            "data\.max_response_length=[0-9]+"
    _assert "data.train_files" "$TRAIN_FILE" "data\.train_files=[^ ]+"
    # The mode switch itself: if dnorm_scales reached the trainer, the tracker
    # froze at step 0 and whatever this script scrapes is just its own input.
    if grep -qE 'dnorm_scales' "$LOG"; then
        say "FATAL: dnorm_scales reached the trainer. Supplied scales freeze the"
        say "  tracker at step 0, so nothing was measured and any output would"
        say "  be the values that were passed in. This calibration is VOID."
        fail=1
    else
        say "  ok  no dnorm_scales passed (tracker was free to measure)"
    fi
else
    say "FATAL: no log at $LOG"
    fail=1
fi
if (( fail )); then
    say "the trainer did not run the intended configuration; any scales"
    say "produced here are VOID. Do NOT use them."
    exit 1
fi
if (( rc != 0 )); then
    # Not fatal by itself: verl exits non-zero during DataLoader teardown even on
    # a clean finish. The scrape below is what decides.
    say "note: trainer exited $rc (verl does this on clean finishes too)"
fi

# ---------------------------------------------------------------------------
#  scrape the frozen s_i
# ---------------------------------------------------------------------------
# Read out of the metrics line rather than recomputed here, so this script and
# the trainer cannot disagree about what was frozen.
DATASET_NAME="$DATASET_NAME" WANT_LEN="$MAX_RESPONSE_LENGTH" \
python3 - "$LOG" "$OUT_JSON" "$CALIB_STEPS" "$DATA_SEED" <<'PYEOF'
import json, os, re, sys

log, out, steps, seed = sys.argv[1:5]
txt = open(log, errors="replace").read()

names = ["math", "code", "if"]
scales = {}
for n in names:
    hits = re.findall(rf"mt_opd/dnorm/scale_{n}:([-\d.eE+]+)", txt)
    if hits:
        scales[n] = float(hits[-1])
frozen_hits = re.findall(r"mt_opd/dnorm/scale_frozen:([-\d.eE+]+)", txt)
frozen = float(frozen_hits[-1]) if frozen_hits else None

if len(scales) != 3:
    sys.exit(f"FATAL: scraped {len(scales)}/3 scales from {log}.\n"
             "       The run probably died before the tracker froze; read the log.")
# Without this the numbers are a running average caught mid-flight, not the
# frozen value training would use.
if frozen != 1.0:
    sys.exit(f"FATAL: scale_frozen={frozen}, so the tracker never froze. The "
             "values above are a partial average, not a calibration.")
if not all(v > 0 for v in scales.values()):
    sys.exit(f"FATAL: non-positive scale in {scales} -- s_i is a DIVISOR.")

# Sanity band against the calibration this repository ships (config/scales.json).
# Deliberately WIDE (0.3x to 3x): it is meant to catch "loaded the wrong
# checkpoint" or "fed the wrong prompt set" -- errors of that order -- and NOT
# sampling noise, which is 20-30% and expected.
#
# 🔴 The shipped values were measured on SingleCap. Since s_i is
# dataset-specific, the band is only meaningful there -- on another dataset it
# would fire on a CORRECT calibration, so it is skipped and only positivity is
# enforced.
ref = {"math": 3.575282335281372, "code": 7.382894992828369,
       "if": 1.6719328165054321}
dataset = os.environ["DATASET_NAME"]
if dataset == "SingleCap":
    off = [f"{n}: {scales[n]:.3f} vs shipped {ref[n]:.3f}"
           for n in names if not (0.3 < scales[n] / ref[n] < 3.0)]
    if off:
        print("FATAL: a scale is more than 3x off the shipped calibration:",
              file=sys.stderr)
        for w in off:
            print("   ", w, file=sys.stderr)
        print("    That is a checkpoint or data problem, not sampling noise.",
              file=sys.stderr)
        sys.exit(1)
else:
    print(f"[calib] dataset is '{dataset}', not SingleCap: skipping the "
          f"reference band, since s_i is dataset-specific.")

payload = {
    "_comment": [
        "Measured by calibrate_scales.sh. s_i is the per-teacher divisor in",
        "w ∝ (||teacher_i - ref|| / s_i)^gamma.",
        "`dataset` is the manifest's `name`, and `max_response_length` is part of s_i's",
        "definition, not metadata -- train_trustmopd.sh asserts on both.",
    ],
    # teacher_domains order is [math, code, if] and `scales` is a PARALLEL list.
    "teacher_domains": names,
    "scales": [scales[n] for n in names],
    "calib_steps": int(steps),
    "data_seed": int(seed),
    "dataset": dataset,
    "max_response_length": int(os.environ["WANT_LEN"]),
}
json.dump(payload, open(out, "w"), indent=2)
print(f"[calib] s_i = {payload['scales']}")
print(f"[calib] wrote {out}")
PYEOF
src=$?

if (( src != 0 )); then
    say "FAILED to extract the scales. See ${LOG#"$ROOT"/}"
    exit 1
fi
say "done. train_trustmopd.sh will now read ${OUT_JSON#"$ROOT"/}"
say "verify it without taking a GPU:  bash train_trustmopd.sh --dry"
