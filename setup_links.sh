#!/usr/bin/env bash
# =============================================================================
#  setup_links.sh -- point TrustMOPD at the dataset and the four checkpoints
# =============================================================================
#
# WHAT IT DOES
#   Creates two symlinks inside this repository directory and VERIFIES their
#   targets:
#
#       data/    -> the SingleCap dataset directory
#       models/  -> the directory holding the four Open-MOPD SmolLM3-3B models
#
#   Everything else in this repository is self-contained. These two are links
#   because the dataset is ~208MB and the models are ~6.3GB each (~25GB for the
#   four), and copying them would duplicate data that already exists on the
#   machine.
#
# WHY THERE ARE NO DEFAULT VALUES
#   A default would hardcode one machine's absolute path into this repository,
#   which is exactly what this directory must not contain. Both sources are
#   REQUIRED arguments; the script prints what it wants and exits if they are
#   missing.
#
# WHAT "VERIFIED" MEANS HERE -- content, not presence
#   The realistic failure is not a missing directory, it is a HALF-COPIED one
#   left behind by an interrupted copy. `[ -d ]` sails straight past that, and
#   the run then dies hours later inside a Ray worker as a confusing
#   safetensors error. So:
#
#       dataset  train.parquet non-empty, manifest.json parses, and its
#                steps_per_epoch equals the 116 this experiment is defined at
#       models   each of the four has a non-empty config.json AND at least one
#                non-empty *.safetensors
#
#   Full checksums are deliberately not done: hashing 25GB would cost minutes
#   on every setup for a failure mode that a size check already catches.
#
# USAGE
#   Models from Hugging Face (the default source), at the commits pinned in
#   config/assets.json. MODELS_DIR is where they are downloaded to (~26 GB --
#   put it on a LOCAL disk):
#
#     DATA_SRC=/path/to/SingleCap MODELS_DIR=/local/disk/models bash setup_links.sh
#
#   Models you already have (a directory holding the four subdirectories):
#
#     DATA_SRC=/path/to/SingleCap MODELS_SRC=/path/to/models bash setup_links.sh
#
#   bash setup_links.sh --check     # verify the existing links, change nothing
#
#   DATA_SRC is built by prepare_singlecap.py.
#
# IDEMPOTENT
#   A link that already points at the requested target is verified and left
#   alone. A link pointing somewhere else is reported and replaced only when
#   RELINK=1 is given, so a working setup cannot be silently repointed.
# =============================================================================
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# The experiment is defined at 116 steps = 7458 rows / batch 64. A dataset with
# a different step count is a DIFFERENT experiment, not a variation of this one,
# so it is refused here rather than discovered 116 steps later.
WANT_STEPS=116
WANT_ROWS=7458

# The four models this experiment loads. MixSFT appears once but is used TWICE:
# it is the student's initialisation AND the z_ref that every teacher is
# measured against. The official `Final` checkpoint is NOT needed -- it is the
# published result, not an input to training.
MODEL_PREFIX="Open-MOPD-SmolLM3-3B"
WANT_MODELS=(MixSFT RL-Math RL-Code RL-IF)

CHECK_ONLY=0
[[ "${1:-}" == "--check" ]] && CHECK_ONLY=1

ok()   { printf '  ok    %s\n' "$*"; }
bad()  { printf '  BAD   %s\n' "$*" >&2; FAIL=1; }
say()  { printf '[setup] %s\n' "$*"; }
FAIL=0

usage() {
    cat <<'USAGE'
usage:
  DATA_SRC=<dir> MODELS_DIR=<dir> bash setup_links.sh   # models from Hugging Face
  DATA_SRC=<dir> MODELS_SRC=<dir> bash setup_links.sh   # models you already have
  bash setup_links.sh --check

  DATA_SRC    directory containing train.parquet + manifest.json, as built by
              prepare_singlecap.py (SingleCap: 7458 rows, 116 steps,
              single-domain rows -- math 1540 / code 1870 / if 4048)
  MODELS_DIR  where to download the four checkpoints (~26 GB, local disk),
              at the commits pinned in config/assets.json
  MODELS_SRC  directory already containing these four subdirectories:
USAGE
    for m in "${WANT_MODELS[@]}"; do echo "                ${MODEL_PREFIX}-${m}"; done
    cat <<'USAGE'

  RELINK=1    replace an existing link that points elsewhere
USAGE
}

# ---------------------------------------------------------------------------
#  verifiers -- used for both a fresh link and an existing one, so "just made"
#  and "was already here" are held to exactly the same standard
# ---------------------------------------------------------------------------
verify_data() {
    local d="$1" rc=0
    [[ -s "$d/train.parquet" ]]  || { bad "$d/train.parquet missing or empty"; rc=1; }
    [[ -s "$d/manifest.json" ]]  || { bad "$d/manifest.json missing or empty"; rc=1; }
    (( rc )) && return 1
    # manifest.json is the ONLY source of truth for the step count: the trainer
    # reads it too, so a rebuilt dataset cannot silently desynchronise the two.
    WANT_STEPS="$WANT_STEPS" WANT_ROWS="$WANT_ROWS" python3 - "$d/manifest.json" <<'PYEOF' || return 1
import json, os, sys
p = sys.argv[1]
try:
    m = json.load(open(p))
except Exception as e:
    sys.exit(f"  BAD   cannot parse {p}: {e}")
want_s, want_r = int(os.environ["WANT_STEPS"]), int(os.environ["WANT_ROWS"])
got_s, got_r = m.get("steps_per_epoch"), m.get("rows")
if m.get("name") != "SingleCap":
    sys.exit(f"  BAD   manifest name={m.get('name')!r}, expected 'SingleCap'. "
             f"Build the dataset with prepare_singlecap.py.")
if got_s != want_s:
    sys.exit(f"  BAD   manifest steps_per_epoch={got_s}, this experiment is "
             f"defined at {want_s}. A different step count is a different "
             f"experiment, not a variation of this one.")
if got_r != want_r:
    sys.exit(f"  BAD   manifest rows={got_r}, expected {want_r}")
print(f"  ok    dataset {got_r} rows / {got_s} steps / batch "
      f"{m.get('batch_size')} / domains {m.get('domain_counts')}")
PYEOF
    return $?
}

verify_models() {
    local root="$1" rc=0 m d n_w
    for m in "${WANT_MODELS[@]}"; do
        d="$root/${MODEL_PREFIX}-${m}"
        if [[ ! -d "$d" ]]; then
            bad "missing model dir ${MODEL_PREFIX}-${m}"; rc=1; continue
        fi
        if [[ ! -s "$d/config.json" ]]; then
            bad "${MODEL_PREFIX}-${m}: config.json missing or empty"; rc=1; continue
        fi
        # -s on a glob needs the expansion first; count NON-EMPTY shards, because
        # a killed `cp` leaves zero-length files that `-f` happily accepts.
        n_w=0
        for f in "$d"/*.safetensors; do [[ -s "$f" ]] && n_w=$(( n_w + 1 )); done
        if (( n_w == 0 )); then
            bad "${MODEL_PREFIX}-${m}: no non-empty *.safetensors"; rc=1; continue
        fi
        # 🔴 The chat template lives in its OWN file here, not inside
        # tokenizer_config.json (which has no `chat_template` key at all in these
        # checkpoints), and their template differs from upstream SmolLM3's. A
        # copy that dropped the file does not fail to load --
        # the tokenizer silently falls back to no template or to upstream's, and
        # the run trains on a different prompt format than the one evaluated.
        # Nothing downstream would catch it, so it is checked here.
        if [[ ! -s "$d/chat_template.jinja" ]]; then
            bad "${MODEL_PREFIX}-${m}: chat_template.jinja missing or empty"; rc=1; continue
        fi
        ok "${MODEL_PREFIX}-${m}  ($n_w weight shard(s), chat template present)"
    done
    return $rc
}

# ---------------------------------------------------------------------------
#  link one name, idempotently
# ---------------------------------------------------------------------------
make_link() {
    local name="$1" src="$2" dst="$ROOT/$1" cur
    if [[ ! -d "$src" ]]; then
        bad "$name source is not a directory: $src"; return 1
    fi
    src="$(cd -- "$src" && pwd)"
    if [[ -L "$dst" ]]; then
        cur="$(readlink -f "$dst" 2>/dev/null)"
        if [[ "$cur" == "$src" ]]; then
            say "$name/ already links to the requested target; leaving it alone"
            return 0
        fi
        if [[ "${RELINK:-0}" != 1 ]]; then
            bad "$name/ already links to a DIFFERENT target:"
            bad "    current: ${cur:-<broken link>}"
            bad "    wanted : $src"
            bad "    Repointing a working setup silently is how a run ends up"
            bad "    trained on data nobody chose. Pass RELINK=1 on purpose."
            return 1
        fi
        rm -f "$dst"
    elif [[ -e "$dst" ]]; then
        bad "$name/ exists and is NOT a symlink -- refusing to touch it."
        bad "    Inspect it, then move it aside by hand."
        return 1
    fi
    ln -s "$src" "$dst" || { bad "could not create $dst"; return 1; }
    say "$name/ -> $src"
    return 0
}

# ===========================================================================
#  main
# ===========================================================================
if (( CHECK_ONLY )); then
    say "verifying existing links (changing nothing)"
    for n in data models; do
        if [[ -L "$ROOT/$n" ]]; then
            ok "$n/ -> $(readlink "$ROOT/$n")"
        else
            bad "$n/ is not a symlink -- run setup_links.sh first"
        fi
    done
    (( FAIL )) || { verify_data "$ROOT/data" || FAIL=1; }
    (( FAIL )) || { verify_models "$ROOT/models" || FAIL=1; }
    (( FAIL )) && { say "FAILED"; exit 1; }
    say "all verified"
    exit 0
fi

if [[ -z "${DATA_SRC:-}" ]] || [[ -z "${MODELS_SRC:-}" && -z "${MODELS_DIR:-}" ]]; then
    echo "FATAL: DATA_SRC is required, plus MODELS_DIR (download the models from" >&2
    echo "  Hugging Face into it) or MODELS_SRC (use a local copy)." >&2
    echo "  There is no default on purpose: a default would hardcode one" >&2
    echo "  machine's absolute path into this repository directory." >&2
    echo >&2
    usage >&2
    exit 2
fi
if [[ -n "${MODELS_SRC:-}" && -n "${MODELS_DIR:-}" ]]; then
    echo "FATAL: give MODELS_SRC (a local copy) OR MODELS_DIR (download), not both." >&2
    exit 2
fi

# --- models from Hugging Face ---------------------------------------------
# Each repository is fetched at the commit pinned in config/assets.json -- a
# commit is immutable, so this pins the exact bytes to load, not
# "whatever is on main today". The trainer is not told about Hugging Face at
# all: it only ever reads the local directories this produces.
if [[ -z "${MODELS_SRC:-}" ]]; then
    say "downloading the four checkpoints into $MODELS_DIR (pinned commits)"
    python3 - "$ROOT/config/assets.json" "$MODELS_DIR" "$MODEL_PREFIX" "${WANT_MODELS[@]}" <<'PYEOF' || exit 1
import json, os, sys
from huggingface_hub import snapshot_download
pins_path, dest, prefix, *want = sys.argv[1:]
pins = json.load(open(pins_path))["models"]
for m in want:
    spec = pins[m]
    out = os.path.join(dest, f"{prefix}-{m}")
    print(f"[setup]   {spec['repo']}@{spec['revision'][:12]} -> {out}", flush=True)
    try:
        # token=False: anonymous, even if a token is stored on this machine.
        snapshot_download(repo_id=spec["repo"], revision=spec["revision"],
                          local_dir=out, token=False)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"  BAD   download of {spec['repo']} failed: {type(e).__name__}: {e}\n"
                 f"        (if HF_ENDPOINT points at a mirror lacking it, unset HF_ENDPOINT)")
PYEOF
    MODELS_SRC="$MODELS_DIR"
fi

say "repository root: $ROOT"
make_link data   "$DATA_SRC"   || FAIL=1
make_link models "$MODELS_SRC" || FAIL=1
(( FAIL )) && { say "FAILED -- no links were left in a half-built state"; exit 1; }

say "verifying the dataset"
verify_data "$ROOT/data" || FAIL=1
say "verifying the four checkpoints"
verify_models "$ROOT/models" || FAIL=1

if (( FAIL )); then
    say "FAILED: the links exist but their targets did not verify."
    say "Training must not start against an unverified model or dataset."
    exit 1
fi

say "done. Next:"
say "  bash train_trustmopd.sh --dry      # preflight, no GPU taken"
say "  STEPS=20 bash train_trustmopd.sh   # short run (~1h, 8 GPUs)"
say "  bash train_trustmopd.sh            # the full 116 steps"
