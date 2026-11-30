#!/usr/bin/env bash
# Exp2-PI (design doc §4.5, §8.2): the partially informed swarm at informed fraction p.
#
#   ./partially_informed.sh                              # p = 0.2, the full protocol (several hours)
#   ./partially_informed.sh --p 0.5
#   ./partially_informed.sh --quick               # smoke run: 1 seed, 60 evals, 120 s, p in {1, 0.2}
#   ./partially_informed.sh --stages test --tag pi0.2_20261130-120000   # re-test earlier runs
#
# Stages (--stages, comma-separated, default pi,fi,adaptive,test):
#   pi        phase 1 at p: Fixed-5 and the ablations Fixed-4 (no alignment), Fixed-4 (no cohesion) and
#             Fixed-3 on $PI_TRAIN (M = 32), CMA-ES with $EVALS evaluations, one run per seed in $SEEDS,
#             validated on $PI_VAL at p
#   fi        FI controls: the same four masks at p = 1 on $FI_TRAIN (M = 32), same budget and seeds
#   adaptive  phase 2 at p: Adaptive-25 with $P2_METHOD on schedule $P2_SIM, one run per start point in
#             $STARTS (seed = start), budget $P2_SECONDS each. b_F* (the warm start) is the PI Fixed-5 run
#             with the best validation success-and-collision-free rate (ties: lower task loss)
#   test      python -m experiments.pi_evaluate on every run of this tag plus the FI transfer baselines:
#             every rule at each p in $TEST_PS on $TEST_SPLITS, 2T for p <= 0.2, FI adaptive rules
#             with gamma missing = 0 and 1, and the hand-tuned reference
#
# Every run is tagged <tag>_<stage>[_<mask>]; the default tag is pi<p>_<timestamp>, so each invocation
# is separate. Pass --tag to add stages to an earlier invocation.
#
# Environment overrides [defaults]:
#   MASKS [full no_alignment no_cohesion no_alignment_cohesion] (phase 1, FI controls and test)
#   SEEDS [0 1 2]  STARTS [1 2 3]  EVALS [300]  P2_SECONDS [900]  P2_EVALS (evaluation budget instead of P2_SECONDS)
#   P2_METHOD [cmaes]  P2_SIM [hard]  SAFETY_WEIGHT [configs/base.yaml]  TEST_PS [1 0.5 0.2 0.1]
#   PI_TRAIN [pi_train]  PI_VAL [pi_val]  FI_TRAIN [exp2_train]  FI_VAL [val_id]
#   TEST_SPLITS [pi_test_id,pi_test_ood]  LONG_P_MAX [0.2]
#   FI_ADAPTIVE_RUN [latest p = 1 run of the phase-2 cell with the same safety weight; "none" to skip]
#   HORIZON (override T, quick looks only)  DATA_DIR  DATA_CONFIG  RESULTS_ROOT [results]  PYTHON [.venv/bin/python]
#
# Output: the training runs go to $RESULTS_ROOT/partially_informed/<tag>/ (optimizer/cmaes/ and
# optimizer_phase2/), apart from the Exp1 / Exp2 runs, so they never become the "latest run" of
# optimizer.eval, optimizer.compare or run_adaptive --init auto. The test sweep goes to
# $RESULTS_ROOT/partially_informed/<timestamp>_<tag>/ and the log to $RESULTS_ROOT/partially_informed/<tag>.log.

set -euo pipefail

# Everything runs inside main(), which bash parses completely before it starts: editing this file
# while a run is in progress cannot change what that run executes.
main() {
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"        # the project root (this script lives there)
cd "$ROOT"

P=0.2
TAG=""
STAGES="pi,fi,adaptive,test"
QUICK=0

usage() { sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --p) P="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --stages) STAGES="$2"; shift 2 ;;
    --quick) QUICK=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 2 ;;
  esac
done

if ! awk -v p="$P" 'BEGIN { exit !(p > 0 && p < 1) }'; then
  echo "--p must be in (0, 1); p = 1 is the fully informed setting (Exp1 / Exp2)" >&2
  exit 2
fi

if [[ $QUICK -eq 1 ]]; then
  : "${SEEDS:=0}" "${STARTS:=1}" "${EVALS:=60}" "${P2_SECONDS:=120}" "${TEST_PS:=1 0.2}"
fi
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="python"
SEEDS="${SEEDS:-0 1 2}"
STARTS="${STARTS:-1 2 3}"
EVALS="${EVALS:-300}"
P2_SECONDS="${P2_SECONDS:-900}"
P2_METHOD="${P2_METHOD:-cmaes}"
P2_SIM="${P2_SIM:-hard}"
TEST_PS="${TEST_PS:-1 0.5 0.2 0.1}"
PI_TRAIN="${PI_TRAIN:-pi_train}"
PI_VAL="${PI_VAL:-pi_val}"
FI_TRAIN="${FI_TRAIN:-exp2_train}"
FI_VAL="${FI_VAL:-val_id}"
TEST_SPLITS="${TEST_SPLITS:-pi_test_id,pi_test_ood}"
LONG_P_MAX="${LONG_P_MAX:-0.2}"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT/results}"
TAG="${TAG:-pi${P}_$(date +%Y%m%d-%H%M%S)}"
read -r -a MASK_LIST <<< "${MASKS:-full no_alignment no_cohesion no_alignment_cohesion}"

PI_ROOT="$RESULTS_ROOT/partially_informed/$TAG"      # this invocation's training runs
COMMON=(--results-root "$PI_ROOT")
[[ -n "${DATA_DIR:-}" ]] && COMMON+=(--data-dir "$DATA_DIR")
[[ -n "${DATA_CONFIG:-}" ]] && COMMON+=(--data-config "$DATA_CONFIG")
[[ -n "${HORIZON:-}" ]] && COMMON+=(--horizon "$HORIZON")
SAFETY=()
[[ -n "${SAFETY_WEIGHT:-}" ]] && SAFETY=(--safety-weight "$SAFETY_WEIGHT")
if [[ -n "${P2_EVALS:-}" ]]; then
  P2_BUDGET=(--evals "$P2_EVALS" --no-time-limit)
else
  P2_BUDGET=(--seconds "$P2_SECONDS")
fi

mkdir -p "$RESULTS_ROOT/partially_informed"
LOG="$RESULTS_ROOT/partially_informed/$TAG.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG" >&2; }

# Run one Python command with its output in the log; print the folder from its final "results: <dir>" line.
run_py() {
  local out=""
  if ! out=$("$PYTHON" "$@" 2>&1 | tee -a "$LOG" | awk '/^results: /{dir=$2} END{print dir}') || [[ -z "$out" ]]; then
    say "FAILED: $PYTHON $*"
    say "see the end of $LOG"
    return 1
  fi
  echo "$out"
}

# Complete run folders of a stage, in name order: this tag's results folder, then the shared
# folders, where runs of the tag were written before the separate layout (the tag is unique).
runs_of() {  # sub_dir pattern
  local d base
  for base in "$PI_ROOT" "$RESULTS_ROOT"; do
    for d in "$base/$1"/$2; do
      [[ -f "$d/result.json" ]] && echo "$d"
    done
  done
  return 0
}

has_stage() { [[ ",$STAGES," == *",$1,"* ]]; }

say "Exp2-PI: p = $P, tag $TAG, stages $STAGES"
say "seeds [$SEEDS], starts [$STARTS], phase-1 evals $EVALS, phase-2 $P2_METHOD/$P2_SIM ${P2_BUDGET[*]}," \
    "safety weight ${SAFETY_WEIGHT:-config}, test p [$TEST_PS] on $TEST_SPLITS"

P1_SUB="optimizer/cmaes"
P2_SUB="optimizer_phase2/${P2_METHOD}_${P2_SIM}"
FI_P2_BASE="$RESULTS_ROOT/$P2_SUB"                   # the Exp2 runs, for the FI transfer baseline

# ---------------------------------------------------------------- phase 1 at p and the FI controls
phase1() {  # stage p train val
  local stage=$1 p=$2 train=$3 val=$4 mask seed dir
  for mask in "${MASK_LIST[@]}"; do
    for seed in $SEEDS; do
      say "$stage: Fixed $mask, seed $seed (p = $p, $train)"
      dir=$(run_py -m optimizer.run --method cmaes --mask "$mask" --seed "$seed" --evals "$EVALS" \
            --split "$train" --validate "$val" --p "$p" --tag "${TAG}_${stage}_${mask}" "${SAFETY[@]}" "${COMMON[@]}")
      say "  -> $dir"
    done
  done
}

has_stage pi && phase1 pi "$P" "$PI_TRAIN" "$PI_VAL"
has_stage fi && phase1 fi 1.0 "$FI_TRAIN" "$FI_VAL"

# ---------------------------------------------------------------- phase 2 at p
if has_stage adaptive; then
  mapfile -t PI_FULL < <(runs_of "$P1_SUB" "*_${TAG}_pi_full")
  if [[ ${#PI_FULL[@]} -eq 0 ]]; then
    say "adaptive: no PI Fixed-5 run with tag ${TAG}_pi_full; run the pi stage first"
    exit 1
  fi
  INIT=$("$PYTHON" - "${PI_FULL[@]}" <<'EOF'
import json, sys
best = None
for d in sys.argv[1:]:
    try:
        v = json.load(open(f"{d}/validation.json"))["optimized"]
        key = (-v["success_and_collision_free"], v["task_loss"])
    except FileNotFoundError:                     # no validation: rank by training loss
        key = (0.0, json.load(open(f"{d}/result.json"))["f_best"])
    if best is None or key < best[0]:
        best = (key, d)
print(best[1])
EOF
)
  say "adaptive: warm start b_F* from $INIT"
  for start in $STARTS; do
    say "adaptive: $P2_METHOD/$P2_SIM, start $start (p = $P, $PI_TRAIN)"
    dir=$(run_py -m optimizer.run_adaptive --method "$P2_METHOD" --sim "$P2_SIM" --p "$P" --split "$PI_TRAIN" \
          --validate "$PI_VAL" --init "$INIT" --start "$start" --seed "$start" --tag "${TAG}_adaptive" \
          "${P2_BUDGET[@]}" "${SAFETY[@]}" "${COMMON[@]}")
    say "  -> $dir"
  done
fi

# ---------------------------------------------------------------- test sweep over p
if has_stage test; then
  RUNS=()                                   # PI rules first, then the FI controls and transfer baselines
  for mask in "${MASK_LIST[@]}"; do
    mapfile -t -O "${#RUNS[@]}" RUNS < <(runs_of "$P1_SUB" "*_${TAG}_pi_${mask}")
  done
  mapfile -t -O "${#RUNS[@]}" RUNS < <(runs_of "$P2_SUB" "*_${TAG}_adaptive")
  for mask in "${MASK_LIST[@]}"; do
    mapfile -t -O "${#RUNS[@]}" RUNS < <(runs_of "$P1_SUB" "*_${TAG}_fi_${mask}")
  done
  FI_ADAPTIVE="${FI_ADAPTIVE_RUN:-}"
  if [[ -z "$FI_ADAPTIVE" ]]; then
    FI_ADAPTIVE=$("$PYTHON" - "$FI_P2_BASE" "${SAFETY_WEIGHT:-}" <<'EOF'
import math, sys
from pathlib import Path
from optimizer.eval import run_settings
from swarm.config import load_sim_params
want = float(sys.argv[2]) if sys.argv[2] else load_sim_params().loss.weights.collision
for d in sorted(Path(sys.argv[1]).glob("*"), reverse=True):
    if (d / "result.json").exists() and (d / "config.yaml").exists():
        s = run_settings(d)
        if s["p"] >= 1 and math.isclose(s["safety_weight"], want):
            print(d)
            break
EOF
)
  fi
  if [[ "$FI_ADAPTIVE" == "none" ]]; then
    say "test: FI_ADAPTIVE_RUN=none, the adaptive transfer baseline is skipped"
  elif [[ -n "$FI_ADAPTIVE" ]]; then
    say "test: FI adaptive transfer baseline $FI_ADAPTIVE"
    RUNS+=("$FI_ADAPTIVE")
  else
    say "test: no FI adaptive run in $FI_P2_BASE with safety weight ${SAFETY_WEIGHT:-config} found;" \
        "the adaptive transfer baseline is skipped"
  fi
  if [[ ${#RUNS[@]} -eq 0 ]]; then
    say "test: no runs with tag $TAG"
    exit 1
  fi
  say "test: ${#RUNS[@]} runs at p = [$TEST_PS] on $TEST_SPLITS"
  TEST_ARGS=(--results-root "$RESULTS_ROOT")
  [[ -n "${DATA_DIR:-}" ]] && TEST_ARGS+=(--data-dir "$DATA_DIR")
  [[ -n "${DATA_CONFIG:-}" ]] && TEST_ARGS+=(--data-config "$DATA_CONFIG")
  [[ -n "${HORIZON:-}" ]] && TEST_ARGS+=(--horizon "$HORIZON")
  dir=$(run_py -m experiments.pi_evaluate --runs "${RUNS[@]}" --ps "$TEST_PS" --splits "$TEST_SPLITS" \
        --long-p-max "$LONG_P_MAX" --hand-tuned --tag "$TAG" "${TEST_ARGS[@]}")
  say "test: summary in $dir/summary.md"
fi

say "done (tag $TAG, log $LOG)"
}

main "$@"; exit $?
