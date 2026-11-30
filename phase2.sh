#!/usr/bin/env bash
# Exp2 (design doc §8.2): the 25-D adaptive rule, the optimizer x smoothing matrix, Time-25, H3 and the tests.
#
#   ./phase2.sh --exp1-tag exp1_20261130-120000          # b_F* from that phase1.sh invocation
#   ./phase2.sh                                          # b_F* = the newest matching Exp1 CMA-ES run (--init auto)
#   ./phase2.sh --quick                                  # smoke run: 2 cells, start 1, 60 s each, test_id only
#   ./phase2.sh --stages test --tag exp2_20261130-120000 # re-test the runs of an earlier invocation
#
# Stages (--stages, comma-separated, default matrix,time,h3,test):
#   matrix  every cell in $CELLS (method:schedule; default the 2x3 matrix, cells A D E F first, then B C) with
#           every start point in $STARTS (start i with seed i; start 1 is the warm start (0, b_F*)), $B_RUN
#           seconds each, on $SPLIT, checkpoints on $VALIDATE
#   time    Time-25 with the protocol: $PROTOCOL, or the matrix cell with the best mean validation
#           success-and-collision-free rate over its starts (ties: lower mean task loss)
#   h3      the protocol trained on $H3_SPLIT (32 episodes of one bottleneck map) instead of $SPLIT (H3)
#   test    optimizer.compare on every run of this tag, once per split in $TEST_SPLITS (fresh evaluation): one
#           row per run, mean ± sd per cell, the warm start (Fixed-5 b_F*) and the hand-tuned rule; then
#           theta_U, the matrix run with the best validation success-and-collision-free rate (ties: task loss)
#
# Every run is tagged <tag>_<stage>; the default tag is exp2_<timestamp>. Pass --tag to add stages to an
# earlier invocation.
#
# Environment overrides [defaults]:
#   CELLS [cmaes:hard lbfgsb:hard lbfgsb:fixed_soft lbfgsb:continuation cmaes:fixed_soft cmaes:continuation]
#   STARTS [1 2 3]  B_RUN [900] (seconds per run)  EVALS (evaluation budget instead of B_RUN)
#   PROTOCOL (method:schedule for time and h3)  INIT [auto] (b_F* source when --exp1-tag is not given)
#   SPLIT [exp2_train]  VALIDATE [val_id]  H3_SPLIT [exp2_train_single_bottleneck]
#   TEST_SPLITS [test_id test_ood and the six test_scale_n{20,50,100}_{fixed_area,fixed_density} splits]
#   SAFETY_WEIGHT [configs/base.yaml]  HORIZON (quick looks only)  DATA_DIR  DATA_CONFIG  RESULTS_ROOT [results]
#   PYTHON [.venv/bin/python]
#
# Output: the runs in results/optimizer_phase2/<cell>/<timestamp>_seed<i>_start<i>_<tag>_<stage>/, the comparisons
# in results/optimizer/compare/<timestamp>_<tag>_<split>/, and in results/experiments/<tag>/: log.txt, runs.txt,
# summary.md, protocol.txt and theta_U.txt (the run folder of theta_U, e.g. FI_ADAPTIVE_RUN for partially_informed.sh).

set -euo pipefail

# Everything runs inside main(), which bash parses completely before it starts: editing this file
# while a run is in progress cannot change what that run executes.
main() {
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"        # the project root (this script lives there)
cd "$ROOT"

TAG=""
STAGES="matrix,time,h3,test"
QUICK=0
EXP1_TAG=""

usage() { sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --stages) STAGES="$2"; shift 2 ;;
    --exp1-tag) EXP1_TAG="$2"; shift 2 ;;
    --quick) QUICK=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 2 ;;
  esac
done

if [[ $QUICK -eq 1 ]]; then
  : "${CELLS:=cmaes:hard lbfgsb:hard}" "${STARTS:=1}" "${B_RUN:=60}" "${TEST_SPLITS:=test_id}"
fi
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="python"
CELLS="${CELLS:-cmaes:hard lbfgsb:hard lbfgsb:fixed_soft lbfgsb:continuation cmaes:fixed_soft cmaes:continuation}"
STARTS="${STARTS:-1 2 3}"
B_RUN="${B_RUN:-900}"
SPLIT="${SPLIT:-exp2_train}"
VALIDATE="${VALIDATE:-val_id}"
H3_SPLIT="${H3_SPLIT:-exp2_train_single_bottleneck}"
SCALE="test_scale_n20_fixed_area test_scale_n20_fixed_density test_scale_n50_fixed_area"
SCALE+=" test_scale_n50_fixed_density test_scale_n100_fixed_area test_scale_n100_fixed_density"
TEST_SPLITS="${TEST_SPLITS:-test_id test_ood $SCALE}"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT/results}"
TAG="${TAG:-exp2_$(date +%Y%m%d-%H%M%S)}"

COMMON=(--results-root "$RESULTS_ROOT" --validate "$VALIDATE")
[[ -n "${DATA_DIR:-}" ]] && COMMON+=(--data-dir "$DATA_DIR")
[[ -n "${DATA_CONFIG:-}" ]] && COMMON+=(--data-config "$DATA_CONFIG")
[[ -n "${HORIZON:-}" ]] && COMMON+=(--horizon "$HORIZON")
[[ -n "${SAFETY_WEIGHT:-}" ]] && COMMON+=(--safety-weight "$SAFETY_WEIGHT")
if [[ -n "${EVALS:-}" ]]; then
  BUDGET=(--evals "$EVALS" --no-time-limit)
else
  BUDGET=(--seconds "$B_RUN")
fi

OUT="$RESULTS_ROOT/experiments/$TAG"
mkdir -p "$OUT"
LOG="$OUT/log.txt"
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

has_stage() { [[ ",$STAGES," == *",$1,"* ]]; }

# Complete run folders of this tag: <cell folder> <stage>
runs_of() {
  local d
  for d in "$RESULTS_ROOT/optimizer_phase2/$1"/*_start*_"${TAG}_$2"; do
    [[ -f "$d/result.json" ]] && echo "$d"
  done
  return 0
}

matrix_runs() {
  local cell
  for cell in $CELLS; do
    runs_of "${cell%%:*}_${cell##*:}" matrix
  done
}

# b_F*: the best Exp1 run of --exp1-tag (phase1.sh's b_F_star.txt), else $INIT (auto: run_adaptive's lookup).
INIT_ARG="${INIT:-auto}"
if [[ -n "$EXP1_TAG" ]]; then
  BFILE="$RESULTS_ROOT/experiments/$EXP1_TAG/b_F_star.txt"
  if [[ ! -s "$BFILE" ]]; then
    echo "--exp1-tag $EXP1_TAG: $BFILE not found; run ./phase1.sh (its test stage picks b_F*) first" >&2
    exit 2
  fi
  INIT_ARG="$(cat "$BFILE")"
fi

say "Exp2: tag $TAG, stages $STAGES"
say "cells [$CELLS], starts [$STARTS], ${BUDGET[*]} per run on $SPLIT, b_F* from $INIT_ARG," \
    "safety weight ${SAFETY_WEIGHT:-config}, test splits [$TEST_SPLITS]"

train() {  # stage method schedule controller split
  local stage=$1 method=$2 sim=$3 controller=$4 split=$5 start dir
  for start in $STARTS; do
    say "$stage: $method/$sim, $controller, start $start ($split)"
    dir=$(run_py -m optimizer.run_adaptive --method "$method" --sim "$sim" --controller "$controller" \
          --split "$split" --start "$start" --seed "$start" --init "$INIT_ARG" --tag "${TAG}_${stage}" \
          "${BUDGET[@]}" "${COMMON[@]}")
    echo "$dir" >> "$OUT/runs.txt"
    say "  -> $dir"
  done
}

# Best run folder, or best cell (with "cells"), by validation success-and-collision-free, then task loss.
pick_best() {
  "$PYTHON" - "$@" <<'EOF'
import json, sys
from collections import defaultdict
from pathlib import Path
mode, dirs = sys.argv[1], sys.argv[2:]
scores = defaultdict(list)
for d in dirs:
    try:
        v = json.load(open(Path(d) / "validation.json"))["selected"]
    except FileNotFoundError:
        continue
    key = Path(d).parent.name if mode == "cells" else d
    scores[key].append((v["success_and_collision_free"], v["task_loss"]))
if scores:
    best = min(scores, key=lambda k: (-sum(s for s, _ in scores[k]) / len(scores[k]),
                                      sum(t for _, t in scores[k]) / len(scores[k])))
    print(best)
EOF
}

if has_stage matrix; then
  for cell in $CELLS; do
    train matrix "${cell%%:*}" "${cell##*:}" adaptive "$SPLIT"
  done
fi

if has_stage time || has_stage h3; then
  if [[ -n "${PROTOCOL:-}" ]]; then
    P_METHOD="${PROTOCOL%%:*}"; P_SIM="${PROTOCOL##*:}"
  else
    mapfile -t MATRIX < <(matrix_runs)
    if [[ ${#MATRIX[@]} -eq 0 ]]; then
      say "no matrix runs with tag $TAG to choose the protocol from; run the matrix stage or set PROTOCOL"
      exit 1
    fi
    BEST_CELL=$(pick_best cells "${MATRIX[@]}")
    if [[ -z "$BEST_CELL" ]]; then
      say "no matrix run of tag $TAG has a validation.json to choose the protocol from; set PROTOCOL"
      exit 1
    fi
    P_METHOD="${BEST_CELL%%_*}"; P_SIM="${BEST_CELL#*_}"
  fi
  echo "${P_METHOD}:${P_SIM}" > "$OUT/protocol.txt"
  say "protocol for Time-25 and H3: $P_METHOD/$P_SIM"
  has_stage time && train time "$P_METHOD" "$P_SIM" time "$SPLIT"
  has_stage h3 && train h3 "$P_METHOD" "$P_SIM" adaptive "$H3_SPLIT"
fi

if has_stage test; then
  mapfile -t RUNS < <(matrix_runs)                    # start-1 runs first, so the warm-start row is b_F*
  if [[ -f "$OUT/protocol.txt" ]]; then
    P="$(cat "$OUT/protocol.txt")"
    mapfile -t -O "${#RUNS[@]}" RUNS < <(runs_of "${P%%:*}_${P##*:}_time" time)
    mapfile -t -O "${#RUNS[@]}" RUNS < <(runs_of "${P%%:*}_${P##*:}" h3)
  fi
  if [[ ${#RUNS[@]} -eq 0 ]]; then
    say "test: no runs with tag $TAG"
    exit 1
  fi
  {
    echo "# Exp2: $TAG"
    echo
    echo "$(date '+%Y-%m-%d %H:%M'): ${#RUNS[@]} runs; cells [$CELLS], starts [$STARTS], ${BUDGET[*]} per run"
    [[ -f "$OUT/protocol.txt" ]] && echo && echo "Protocol for Time-25 and H3: \`$(cat "$OUT/protocol.txt")\`"
    echo
  } > "$OUT/summary.md"
  for split in ${TEST_SPLITS//,/ }; do
    say "test: ${#RUNS[@]} runs on $split"
    dir=$(run_py -m optimizer.compare --runs "${RUNS[@]}" --eval-split "$split" --tag "${TAG}_${split}" \
          --results-root "$RESULTS_ROOT")
    echo "- \`$split\`: $dir/comparison.md" >> "$OUT/summary.md"
    say "  -> $dir/comparison.md"
  done
  mapfile -t MATRIX < <(matrix_runs)
  if [[ ${#MATRIX[@]} -gt 0 ]]; then
    THETA_U=$(pick_best runs "${MATRIX[@]}")
    if [[ -n "$THETA_U" ]]; then
      echo "$THETA_U" > "$OUT/theta_U.txt"
      printf '\ntheta_U (best validation success-and-collision-free among the matrix runs): `%s`\n' \
        "$THETA_U" >> "$OUT/summary.md"
      say "test: theta_U = $THETA_U"
    fi
  fi
  say "test: summary in $OUT/summary.md"
fi

say "done (tag $TAG, log $LOG)"
}

main "$@"; exit $?
