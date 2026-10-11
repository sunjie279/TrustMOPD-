#!/usr/bin/env bash
# =============================================================================
#  stop_trustmopd.sh -- stop a run completely, and prove it
# =============================================================================
#
#   bash stop_trustmopd.sh            # look, change nothing
#   bash stop_trustmopd.sh --kill     # actually stop it
#
# Success is a single printed line: `CLEAN: no processes, all N cards free.`
# Anything else means something is still holding GPU memory.
#
# THE THREE STEPS ARE ORDERED, AND THE ORDER MATTERS
#
# 1. OUTERMOST SCRIPT FIRST, then its children.
#    Kill a python child while its parent loop is alive and the loop
#    immediately starts the next thing. Here
#    the whole chain is one process group (train_trustmopd.sh deliberately uses
#    plain `&` and never `setsid`), so one signal to the GROUP does it in the
#    right order.
#
# 2. SIGTERM, AND GIVE RAY A TEARDOWN WINDOW.
#    SIGKILL leaves the vLLM engine subprocesses orphaned onto init (ppid=1),
#    each still holding its share of GPU memory with no parent left to ask.
#    SIGTERM lets Ray dismantle its workers, which takes about 15 seconds.
#
# 3. VERIFY, AND FIND LEFTOVERS BY PROCESS NAME, NOT BY PID.
#    🔴 `nvidia-smi --query-compute-apps=pid` reports PIDs in the HOST pid
#    namespace. Inside a container /proc has no such entry, so looking them up
#    there wrongly suggests another container is holding the cards. Search by
#    process NAME instead.
#
# NEVER DO
#   ❌ `pkill -f ray` / `pkill -f main_ppo` -- on a shared machine those
#      patterns will kill someone else's training.
#   ❌ kill a process that holds GPU utilisation but no GPU memory. It is not
#      this run; leave it alone.
#   ⚠️ `pkill -f <pattern>` can also match the shell you are typing in. The
#      `[x]yz` bracket trick below exists to keep grep from matching itself.
# =============================================================================
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
GPUS="${GPUS:-8}"
# Below this, a card counts as free. MEMORY is the only usable signal:
# utilisation can read high on a card that is actually available.
FREE_MB="${FREE_MB:-2000}"

KILL=0
[[ "${1:-}" == "--kill" ]] && KILL=1

say() { echo "[stop] $*"; }

# ---------------------------------------------------------------------------
#  find this repository's processes -- scoped to THIS directory
# ---------------------------------------------------------------------------
# Scoped by the repository path so a run launched from a different checkout is not
# touched. `$$` and this script's own pgid are excluded, otherwise an idle
# machine reports "1 process still running".
MY_PGID=$(ps -o pgid= -p $$ | tr -d ' ')

our_pgids() {
    ps -eo pgid,cmd --no-headers 2>/dev/null \
      | grep -F "$ROOT" \
      | grep -v 'stop_trustmopd' \
      | awk '{print $1}' | tr -d ' ' | sort -u \
      | grep -v "^${MY_PGID}$"
}

# Orphaned vLLM engines are matched by NAME, in this container's own pid
# namespace. The bracket keeps grep from matching its own command line.
orphan_engines() {
    ps -eo pid,ppid,cmd --no-headers 2>/dev/null | grep 'VLLM::[E]ngineCore'
}

busy_gpus() {
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null \
      | awk -F', ' -v t="$FREE_MB" '$2 >= t {print $1" ("$2" MiB)"}'
}

report() {
    local pg eng gpu n_pg=0
    say "repository: $ROOT"
    pg=$(our_pgids)
    if [[ -n "$pg" ]]; then
        n_pg=$(wc -l <<< "$pg")
        say "process groups belonging to this repository: $(tr '\n' ' ' <<< "$pg")"
        ps -eo pgid,pid,etime,cmd --no-headers 2>/dev/null | grep -F "$ROOT" \
          | grep -v 'stop_trustmopd' | cut -c1-140 | sed 's/^/    /'
    else
        say "process groups belonging to this repository: none"
    fi
    eng=$(orphan_engines)
    if [[ -n "$eng" ]]; then
        say "vLLM engine processes still alive:"
        sed 's/^/    /' <<< "$eng" | cut -c1-140
    else
        say "vLLM engine processes still alive: none"
    fi
    gpu=$(busy_gpus)
    if [[ -n "$gpu" ]]; then
        say "GPUs holding >= ${FREE_MB} MiB: $(tr '\n' ' ' <<< "$gpu")"
    else
        say "GPUs holding >= ${FREE_MB} MiB: none (all $GPUS free)"
    fi
    echo "$n_pg"
}

# ===========================================================================
#  main
# ===========================================================================
say "=== BEFORE ==="
report > /dev/null
report | grep -v '^[0-9]*$'

if (( ! KILL )); then
    echo
    say "look-only. To actually stop it:  bash stop_trustmopd.sh --kill"
    exit 0
fi

echo
say "=== STOPPING ==="
pgids=$(our_pgids)
if [[ -z "$pgids" ]]; then
    say "nothing of ours is running"
else
    # Step 1+2: signal the GROUP, outermost-first ordering handled for us, and
    # SIGTERM so Ray gets to dismantle its workers.
    while read -r pg; do
        [[ -n "$pg" ]] || continue
        say "kill -TERM -$pg"
        kill -TERM -"$pg" 2>/dev/null || say "  (already gone)"
    done <<< "$pgids"

    say "giving Ray 15s to tear down its workers"
    for i in $(seq 15); do
        sleep 1
        [[ -z "$(our_pgids)" ]] && { say "  all gone after ${i}s"; break; }
    done

    # Only now, and only for what refused to go.
    left=$(our_pgids)
    if [[ -n "$left" ]]; then
        say "still alive after SIGTERM; escalating to SIGKILL for: $(tr '\n' ' ' <<< "$left")"
        while read -r pg; do
            [[ -n "$pg" ]] || continue
            kill -9 -"$pg" 2>/dev/null
        done <<< "$left"
        sleep 3
    fi
fi

# Orphaned engines have no parent left to signal, so they are addressed
# individually and by name.
eng=$(orphan_engines | awk '{print $1}')
if [[ -n "$eng" ]]; then
    say "terminating orphaned vLLM engines: $(tr '\n' ' ' <<< "$eng")"
    while read -r p; do [[ -n "$p" ]] && kill -TERM "$p" 2>/dev/null; done <<< "$eng"
    sleep 10
    eng=$(orphan_engines | awk '{print $1}')
    if [[ -n "$eng" ]]; then
        say "still there; SIGKILL: $(tr '\n' ' ' <<< "$eng")"
        while read -r p; do [[ -n "$p" ]] && kill -9 "$p" 2>/dev/null; done <<< "$eng"
        sleep 3
    fi
fi

# ===========================================================================
#  verify -- both conditions, or it is not clean
# ===========================================================================
echo
say "=== AFTER ==="
report | grep -v '^[0-9]*$'
echo

n_proc=$(our_pgids | grep -c . || true)
n_eng=$(orphan_engines | grep -c . || true)
n_busy=$(busy_gpus | grep -c . || true)

if (( n_proc == 0 && n_eng == 0 && n_busy == 0 )); then
    say "CLEAN: no processes, all $GPUS cards free."
    exit 0
fi
say "NOT CLEAN: $n_proc process group(s), $n_eng engine(s), $n_busy busy GPU(s)."
say "  If the busy GPUs hold memory but none of the processes above are ours,"
say "  another job on this machine owns them -- do not kill it."
exit 1
