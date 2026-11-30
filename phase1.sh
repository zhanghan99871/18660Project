#!/usr/bin/env bash
# Exp1 (design doc §8.2): the 5-D fixed rule, black-box optimizers on one evaluation budget.
#
#   ./phase1.sh                                   # the full protocol: 4 methods x 5 seeds + the 3-D ablation x 5
#   ./phase1.sh --quick                           # smoke run: seed 0 only, 40 evaluations per run
#   ./phase1.sh --stages test --tag exp1_20261130-120000      # re-test the runs of an earlier invocation
#
# Stages (--stages, comma-separated, default runs,ablation,test):
#   runs      every method in $METHODS with every seed in $SEEDS on $SPLIT (M = 16), $EVALS evaluations
#             each, validated on $VALIDATE
#   ablation  CMA-ES with each behavior mask in $ABLATION_MASKS (default the 3-D no_alignment_cohesion),
#             same seeds and budget
#   test      optimizer.compare on every run of this tag, once per split in $TEST_SPLITS (fresh
#             evaluation): one row per run and mean ± sd per method; then b_F*, the full-mask run with
#             the best validation success-and-collision-free rate (ties: lower task loss)
#
# Every run is tagged <tag> (ablations <tag>_<mask>); the default tag is exp1_<timestamp>. Pass --tag to
# add stages to an earlier invocation.
#
# Environment overrides [defaults]:
#   METHODS [random bo cmaes diffevo]  SEEDS [0 1 2 3 4]  EVALS [300]  ABLATION_MASKS [no_alignment_cohesion]
#   SPLIT [exp1_train]  VALIDATE [val_id]  TEST_SPLITS [test_id]  SAFETY_WEIGHT [configs/base.yaml]
#   HORIZON (override T, quick looks only)  DATA_DIR  DATA_CONFIG  RESULTS_ROOT [results]  PYTHON [.venv/bin/python]
#
# Output: the runs in results/optimizer/<method>/<timestamp>_seed<S>_<tag>[_<mask>]/ (the standard Exp1
# location, where phase2.sh and run_adaptive --init auto look), the comparisons in
# results/optimizer/compare/<timestamp>_<tag>_<split>/, and in results/experiments/<tag>/: log.txt (output of
# every command), runs.txt, summary.md and b_F_star.txt (the run folder of b_F*, read by phase2.sh --exp1-tag).

set -euo pipefail

# Everything runs inside main(), which bash parses completely before it starts: editing this file
# while a run is in progress cannot change what that run executes.
main() {
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"        # the project root (this script lives there)
cd "$ROOT"

TAG=""
STAGES="runs,ablation,test"
QUICK=0

usage() { sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --stages) STAGES="$2"; shift 2 ;;
    --quick) QUICK=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 2 ;;
  esac
done

if [[ $QUICK -eq 1 ]]; then
  : "${SEEDS:=0}" "${EVALS:=40}"
fi
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="python"
METHODS="${METHODS:-random bo cmaes diffevo}"
SEEDS="${SEEDS:-0 1 2 3 4}"
EVALS="${EVALS:-300}"
ABLATION_MASKS="${ABLATION_MASKS:-no_alignment_cohesion}"
SPLIT="${SPLIT:-exp1_train}"
VALIDATE="${VALIDATE:-val_id}"
TEST_SPLITS="${TEST_SPLITS:-test_id}"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT/results}"
TAG="${TAG:-exp1_$(date +%Y%m%d-%H%M%S)}"

DATA=()
[[ -n "${DATA_DIR:-}" ]] && DATA+=(--data-dir "$DATA_DIR")
[[ -n "${DATA_CONFIG:-}" ]] && DATA+=(--data-config "$DATA_CONFIG")
TRAIN=(--results-root "$RESULTS_ROOT" --split "$SPLIT" --validate "$VALIDATE" --evals "$EVALS" "${DATA[@]}")
[[ -n "${HORIZON:-}" ]] && TRAIN+=(--horizon "$HORIZON")
[[ -n "${SAFETY_WEIGHT:-}" ]] && TRAIN+=(--safety-weight "$SAFETY_WEIGHT")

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

method_dir() {  # the results folder of a method name
  case "$1" in random|random_search) echo random ;; bo|bayesopt) echo bo ;; diffevo|diffusion_evolution) echo diffevo ;;
    *) echo "$1" ;; esac
}

# Complete run folders of this tag: <method dir> <tag suffix>
runs_of() {
  local d
  for d in "$RESULTS_ROOT/optimizer/$(method_dir "$1")"/*_seed*_"$2"; do
    [[ -f "$d/result.json" ]] && echo "$d"
  done
  return 0
}

say "Exp1: tag $TAG, stages $STAGES"
say "methods [$METHODS], seeds [$SEEDS], $EVALS evaluations on $SPLIT, ablation masks [$ABLATION_MASKS]," \
    "safety weight ${SAFETY_WEIGHT:-config}, test splits [$TEST_SPLITS]"

if has_stage runs; then
  for method in $METHODS; do
    for seed in $SEEDS; do
      say "runs: $method, seed $seed"
      dir=$(run_py -m optimizer.run --method "$method" --seed "$seed" --tag "$TAG" "${TRAIN[@]}")
      echo "$dir" >> "$OUT/runs.txt"
      say "  -> $dir"
    done
  done
fi

if has_stage ablation; then
  for mask in $ABLATION_MASKS; do
    for seed in $SEEDS; do
      say "ablation: CMA-ES, mask $mask, seed $seed"
      dir=$(run_py -m optimizer.run --method cmaes --mask "$mask" --seed "$seed" --tag "${TAG}_${mask}" "${TRAIN[@]}")
      echo "$dir" >> "$OUT/runs.txt"
      say "  -> $dir"
    done
  done
fi

if has_stage test; then
  RUNS=()
  for method in $METHODS; do
    mapfile -t -O "${#RUNS[@]}" RUNS < <(runs_of "$method" "$TAG")
  done
  for mask in $ABLATION_MASKS; do
    mapfile -t -O "${#RUNS[@]}" RUNS < <(runs_of cmaes "${TAG}_${mask}")
  done
  if [[ ${#RUNS[@]} -eq 0 ]]; then
    say "test: no runs with tag $TAG"
    exit 1
  fi
  {
    echo "# Exp1: $TAG"
    echo
    echo "$(date '+%Y-%m-%d %H:%M'): ${#RUNS[@]} runs; methods [$METHODS], seeds [$SEEDS], $EVALS evaluations on $SPLIT"
    echo
  } > "$OUT/summary.md"
  for split in ${TEST_SPLITS//,/ }; do
    say "test: ${#RUNS[@]} runs on $split"
    dir=$(run_py -m optimizer.compare --runs "${RUNS[@]}" --eval-split "$split" --tag "${TAG}_${split}" \
          --results-root "$RESULTS_ROOT")
    echo "- \`$split\`: $dir/comparison.md" >> "$OUT/summary.md"
    say "  -> $dir/comparison.md"
  done
  BEST=$("$PYTHON" - "${RUNS[@]}" <<'EOF'
import json, sys
best = None
for d in sys.argv[1:]:
    r = json.load(open(f"{d}/result.json"))
    if r["info"].get("mask", [1] * 5) != [1, 1, 1, 1, 1]:
        continue
    try:
        v = json.load(open(f"{d}/validation.json"))["optimized"]
        key = (-v["success_and_collision_free"], v["task_loss"])
    except FileNotFoundError:                     # no validation: rank by training loss
        key = (0.0, r["f_best"])
    if best is None or key < best[0]:
        best = (key, d)
print(best[1] if best else "")
EOF
)
  if [[ -n "$BEST" ]]; then
    echo "$BEST" > "$OUT/b_F_star.txt"
    printf '\nb_F* (best validation success-and-collision-free among the full-mask runs): `%s`\n' "$BEST" >> "$OUT/summary.md"
    say "test: b_F* = $BEST"
  fi
  say "test: summary in $OUT/summary.md"
fi

say "done (tag $TAG, log $LOG)"
}

main "$@"; exit $?
