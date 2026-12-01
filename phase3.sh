#!/usr/bin/env bash
# Exp3 (design doc §5.5, §6.6, §8.2): amortized warm starts vs the zero-shot adaptive rule theta_U.
#
#   ./phase3.sh --exp2-tag exp2_main                     # theta_U from that phase2.sh invocation
#   THETA_U=results/optimizer_phase2/<cell>/<run> ./phase3.sh
#   ./phase3.sh --mvp --exp2-tag exp2_main               # the doc's minimum: 16 interpolation test maps
#   ./phase3.sh --quick --exp2-tag exp2_main             # smoke run: a few maps, small budgets
#   THETA_U=<PI run> ./phase3.sh --p 0.2                 # Exp3-PI (partially_informed.sh runs this for you)
#   ./phase3.sh --stages report --tag exp3_20261130-120000   # rebuild the report of an earlier invocation
#
# Stages (--stages, comma-separated, default solve,fit,sigma,finetune,oracle,report):
#   solve     theta*_m on the training maps of $TRAIN_SPLIT: CMA-ES (sigma0 $SOLVE_SIGMA0) from theta_U on
#             the adaptation episodes with mu ||theta - theta_U||^2, $B_MAP rollouts per map, one run per mu in $MUS
#   fit       the ridge model g(psi) = theta_U + W psi~; lambda_W in $LAMBDAS (and mu) chosen by the zero-shot
#             task loss on the validation maps of $VAL_SPLIT
#   sigma     only when $SIGMAS has several values: FT-U and FT-A on the validation maps at the largest
#             budget, once per sigma0; the lowest median task loss wins
#   finetune  $METHODS on the maps of each split in $TEST_SPLITS, budgets $BUDGETS (rollouts)
#   oracle    mu = 0 searches from theta_U, g(psi) and (0, b_hand), $ORACLE_BUDGET rollouts each
#   report    anytime curves, Delta_U / Delta_A, budget-to-target (<= 1.1 x oracle), break-even, figures
#
# Every output folder is tagged <tag>_<stage>; the default tag is exp3_<timestamp>. The per-map stages
# resume: rerunning one with the same --tag adds the missing maps to its earlier folder.
#
# --p P (default 1) runs every stage at informed fraction P: only a fraction P of the agents see the
# goal, and theta_U must be an adaptive rule trained at the same P (Exp2-PI); fit, finetune and oracle
# take P from the solves and the model.
#
# Environment overrides [defaults]:
#   THETA_U (run_adaptive folder of theta_U, or a file holding its path; or --exp2-tag)
#   TRAIN_SPLIT [exp3_train]  VAL_SPLIT [exp3_val]  TEST_SPLITS [exp3_test_interp exp3_test_extrap]
#   TRAIN_MAPS, VAL_MAPS, TEST_MAPS (first n maps of each split; default all)
#   MUS [0.01]  LAMBDAS [0.1,1,10,100]  B_MAP [3200]  SOLVE_SIGMA0 [0.2]  SIGMAS [0.2]
#   METHODS [U-0,A-0,FT-cold,FT-U,FT-A]  BUDGETS [0 200 800 3200]  ORACLE_BUDGET [6400]
#   SAFETY_WEIGHT [configs/base.yaml]  HORIZON (quick looks only)  DATA_DIR  DATA_CONFIG  RESULTS_ROOT [results]
#   PYTHON [.venv/bin/python]
#
# Output: results/optimizer_phase3/<solves|models|finetune|oracle|report>/<timestamp>_<tag>_<stage>/, and in
# results/experiments/<tag>/: log.txt, summary.md and one file per stage naming its output folder.

set -euo pipefail

# Everything runs inside main(), which bash parses completely before it starts: editing this file
# while a run is in progress cannot change what that run executes.
main() {
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"        # the project root (this script lives there)
cd "$ROOT"

TAG=""
STAGES="solve,fit,sigma,finetune,oracle,report"
EXP2_TAG=""
QUICK=0
MVP=0
P=1

usage() { sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --stages) STAGES="$2"; shift 2 ;;
    --exp2-tag) EXP2_TAG="$2"; shift 2 ;;
    --p) P="$2"; shift 2 ;;
    --quick) QUICK=1; shift ;;
    --mvp) MVP=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 2 ;;
  esac
done

if ! awk -v p="$P" 'BEGIN { exit !(p > 0 && p <= 1) }'; then
  echo "--p must be in (0, 1]" >&2
  exit 2
fi

if [[ $QUICK -eq 1 ]]; then
  : "${TRAIN_MAPS:=8}" "${VAL_MAPS:=4}" "${TEST_MAPS:=4}" "${B_MAP:=400}" "${BUDGETS:=0 200 800}"
  : "${ORACLE_BUDGET:=800}" "${LAMBDAS:=1,100}"
fi
if [[ $MVP -eq 1 ]]; then
  : "${TEST_SPLITS:=exp3_test_interp}" "${TEST_MAPS:=16}" "${METHODS:=U-0,A-0,FT-U,FT-A}"
fi
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="python"
TRAIN_SPLIT="${TRAIN_SPLIT:-exp3_train}"
VAL_SPLIT="${VAL_SPLIT:-exp3_val}"
TEST_SPLITS="${TEST_SPLITS:-exp3_test_interp exp3_test_extrap}"
MUS="${MUS:-0.01}"
LAMBDAS="${LAMBDAS:-0.1,1,10,100}"
B_MAP="${B_MAP:-3200}"
SOLVE_SIGMA0="${SOLVE_SIGMA0:-0.2}"
SIGMAS="${SIGMAS:-0.2}"
METHODS="${METHODS:-U-0,A-0,FT-cold,FT-U,FT-A}"
BUDGETS="${BUDGETS:-0 200 800 3200}"
ORACLE_BUDGET="${ORACLE_BUDGET:-6400}"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT/results}"
TAG="${TAG:-exp3_$(date +%Y%m%d-%H%M%S)}"

COMMON=(--results-root "$RESULTS_ROOT")
[[ -n "${DATA_DIR:-}" ]] && COMMON+=(--data-dir "$DATA_DIR")
[[ -n "${DATA_CONFIG:-}" ]] && COMMON+=(--data-config "$DATA_CONFIG")
[[ -n "${HORIZON:-}" ]] && COMMON+=(--horizon "$HORIZON")
[[ -n "${SAFETY_WEIGHT:-}" ]] && COMMON+=(--safety-weight "$SAFETY_WEIGHT")
n_maps() { [[ -n "${1:-}" ]] && echo "--n-maps $1" || true; }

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
need() { [[ -s "$OUT/$1" ]] || { say "missing $OUT/$1: run the stage that writes it first"; exit 1; }; cat "$OUT/$1"; }
into() { [[ -s "$OUT/$1" ]] && echo "--into $(cat "$OUT/$1")" || true; }   # resume an earlier folder

if [[ -n "$EXP2_TAG" && -z "${THETA_U:-}" ]]; then
  THETA_U="$RESULTS_ROOT/experiments/$EXP2_TAG/theta_U.txt"
fi

say "Exp3: tag $TAG, stages $STAGES, informed fraction p = $P"
say "theta_U ${THETA_U:-unset}; train $TRAIN_SPLIT (${TRAIN_MAPS:-all} maps), val $VAL_SPLIT (${VAL_MAPS:-all})," \
    "test [$TEST_SPLITS] (${TEST_MAPS:-all}); mu [$MUS], lambda_W [$LAMBDAS], B_map $B_MAP, sigma0 [$SIGMAS]," \
    "budgets [$BUDGETS], oracle $ORACLE_BUDGET, methods $METHODS"

if has_stage solve; then
  if [[ -z "${THETA_U:-}" ]]; then
    say "solve: set THETA_U or pass --exp2-tag (theta_U is the best Exp2 adaptive rule)"
    exit 2
  fi
  : > "$OUT/solves.txt.new"
  for mu in $MUS; do
    say "solve: mu $mu on $TRAIN_SPLIT"
    # shellcheck disable=SC2046
    dir=$(run_py -m optimizer.run_amortized solve --theta-u "$THETA_U" --split "$TRAIN_SPLIT" --mu "$mu" --p "$P" \
          --budget "$B_MAP" --sigma0 "$SOLVE_SIGMA0" --tag "${TAG}_solve_mu${mu}" $(n_maps "${TRAIN_MAPS:-}") \
          $(into "solve_mu${mu}.txt") "${COMMON[@]}")
    echo "$dir" > "$OUT/solve_mu${mu}.txt"
    echo "$dir" >> "$OUT/solves.txt.new"
    say "  -> $dir"
  done
  mv "$OUT/solves.txt.new" "$OUT/solves.txt"
fi

if has_stage fit; then
  mapfile -t SOLVES < <(need solves.txt)
  say "fit: ${#SOLVES[@]} solve folder(s), lambda_W [$LAMBDAS], validation $VAL_SPLIT"
  # shellcheck disable=SC2046
  dir=$(run_py -m optimizer.run_amortized fit --solves "${SOLVES[@]}" --val-split "$VAL_SPLIT" --lambdas "$LAMBDAS" \
        --tag "${TAG}_fit" $(n_maps "${VAL_MAPS:-}") "${COMMON[@]}")
  echo "$dir" > "$OUT/model.txt"
  say "  -> $dir"
fi

TOP_BUDGET=$(echo $BUDGETS | tr ' ,' '\n\n' | sort -n | tail -1)
if has_stage sigma; then
  MODEL=$(need model.txt)
  read -r -a SIG <<< "${SIGMAS//,/ }"
  if [[ ${#SIG[@]} -gt 1 ]]; then
    VAL_DIRS=()
    for sigma in "${SIG[@]}"; do
      say "sigma: FT-U and FT-A on $VAL_SPLIT, sigma0 $sigma, budget $TOP_BUDGET"
      # shellcheck disable=SC2046
      dir=$(run_py -m optimizer.run_amortized finetune --model "$MODEL" --split "$VAL_SPLIT" --methods FT-U,FT-A \
            --budgets "$TOP_BUDGET" --sigma0 "$sigma" --tag "${TAG}_sigma${sigma}" $(n_maps "${VAL_MAPS:-}") \
            $(into "sigma_${sigma}.txt") "${COMMON[@]}")
      echo "$dir" > "$OUT/sigma_${sigma}.txt"
      VAL_DIRS+=("$dir")
    done
    "$PYTHON" -m optimizer.run_amortized select --finetune "${VAL_DIRS[@]}" 2>&1 | tee -a "$LOG" \
      | awk '/^selected_sigma0: /{print $2}' > "$OUT/sigma.txt"
  else
    echo "${SIG[0]}" > "$OUT/sigma.txt"
  fi
  say "sigma: fine-tuning sigma0 $(cat "$OUT/sigma.txt")"
fi

if has_stage finetune; then
  MODEL=$(need model.txt)
  SIGMA=$( [[ -s "$OUT/sigma.txt" ]] && cat "$OUT/sigma.txt" || echo "${SIGMAS%%[ ,]*}" )
  for split in ${TEST_SPLITS//,/ }; do
    say "finetune: $METHODS on $split, budgets [$BUDGETS], sigma0 $SIGMA"
    # shellcheck disable=SC2046
    dir=$(run_py -m optimizer.run_amortized finetune --model "$MODEL" --split "$split" --methods "$METHODS" \
          --budgets "${BUDGETS// /,}" --sigma0 "$SIGMA" --tag "${TAG}_finetune_${split}" $(n_maps "${TEST_MAPS:-}") \
          $(into "finetune_${split}.txt") "${COMMON[@]}")
    echo "$dir" > "$OUT/finetune_${split}.txt"
    say "  -> $dir"
  done
fi

if has_stage oracle; then
  MODEL=$(need model.txt)
  for split in ${TEST_SPLITS//,/ }; do
    say "oracle: $split, 3 starts x $ORACLE_BUDGET rollouts"
    # shellcheck disable=SC2046
    dir=$(run_py -m optimizer.run_amortized oracle --model "$MODEL" --split "$split" --budget "$ORACLE_BUDGET" \
          --sigma0 "$SOLVE_SIGMA0" --tag "${TAG}_oracle_${split}" $(n_maps "${TEST_MAPS:-}") \
          $(into "oracle_${split}.txt") "${COMMON[@]}")
    echo "$dir" > "$OUT/oracle_${split}.txt"
    say "  -> $dir"
  done
fi

if has_stage report; then
  FT=(); ORC=()
  for split in ${TEST_SPLITS//,/ }; do
    [[ -s "$OUT/finetune_${split}.txt" ]] && FT+=("$(cat "$OUT/finetune_${split}.txt")")
    [[ -s "$OUT/oracle_${split}.txt" ]] && ORC+=("$(cat "$OUT/oracle_${split}.txt")")
  done
  if [[ ${#FT[@]} -eq 0 ]]; then
    say "report: no fine-tuning folders for tag $TAG"
    exit 1
  fi
  MODEL=$(need model.txt)
  SOLVE_DIR=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1] + "/model.json"))["solves"])' "$MODEL")
  dir=$(run_py -m optimizer.run_amortized report --finetune "${FT[@]}" --oracle "${ORC[@]}" --solves "$SOLVE_DIR" \
        --tag "${TAG}_report" --results-root "$RESULTS_ROOT")
  echo "$dir" > "$OUT/report.txt"
  {
    echo "# Exp3: $TAG"
    echo
    echo "theta_U: \`${THETA_U:-see the model}\`; model: \`$MODEL\`; fine-tuning sigma0: $(cat "$OUT/sigma.txt" 2>/dev/null || echo "${SIGMAS%%[ ,]*}")"
    echo
    echo "Informed fraction p = $("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1] + "/model.json")).get("p", 1.0))' "$MODEL")"
    echo
    echo "Report: $dir/summary.md (figures anytime.png, gaps.png)"
  } > "$OUT/summary.md"
  say "report: $dir/summary.md"
fi

say "done (tag $TAG, log $LOG)"
}

main "$@"; exit $?
