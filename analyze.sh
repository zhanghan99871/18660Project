#!/usr/bin/env bash
# Analysis of finished experiments (design doc §8.2, §8.3; report Figures 4 and 9).
#
#   ./analyze.sh --exp1-tag exp1_main --exp2-tag exp2_main --pi-tag pi0.2_main
#   ./analyze.sh                                    # the newest exp1_* / exp2_* invocations and PI test sweep
#   ./analyze.sh --stages pi --pi-tag pi0.2_20261201-120000
#   ./analyze.sh --quick                            # smoke run: selected runs only, T-ID, T-OOD, N = 20 scale
#   ./analyze.sh --from results/analysis/<folder>   # resume or redraw an earlier analysis (cached evaluations)
#
# Stages (--stages, comma-separated, default generalization,pi):
#   generalization  every run of the phase1.sh and phase2.sh invocations (each seed and start; SCOPE=selected:
#                   each group's selected run) evaluated on its own training split and on the test splits
#                   $ID_SPLITS (T-ID), $OOD_SPLITS (T-OOD) and $SCALE_SPLITS (T-Scale): the generalization
#                   gap (task loss test - train, success-and-collision-free train - test) per test set, the H3
#                   comparison (multi-map theta_U cell vs single-map H3) and Figure 4 (Fixed-5, Adaptive-25,
#                   Time-25 on T-ID, T-OOD and T-Scale)
#   pi              Figure 9 from the test sweep of the partially_informed.sh invocation --pi-tag (its test
#                   stage): overall and uninformed arrival vs the tested p for every rule, at T and 2T
#
# The stages only read finished runs and never change them. Every evaluation is cached in the analysis
# folder: --from <folder> evaluates only what is missing there (resume) and redraws every figure.
#
# Environment overrides [defaults]:
#   SCOPE [all; selected]  ID_SPLITS [test_id]  OOD_SPLITS [test_ood]
#   SCALE_SPLITS [test_scale_n{20,50,100}_{fixed_area,fixed_density}]
#   HORIZON (override T, quick looks only)  DATA_DIR  DATA_CONFIG  RESULTS_ROOT [results]  PYTHON [.venv/bin/python]
#
# Output: $RESULTS_ROOT/analysis/<timestamp>_<tag>/ (default tag analysis): index.md, log.txt,
# generalization/ (gap.png, gap.md, gap.csv, h3.md, fig4_tests.png, evaluations.json) and pi/ (fig9_<split>.png,
# fig9.csv). Run it after phase1.sh, phase2.sh and partially_informed.sh (docs/analysis.md).

set -euo pipefail

# Everything runs inside main(), which bash parses completely before it starts: editing this file
# while a run is in progress cannot change what that run executes.
main() {
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"        # the project root (this script lives there)
cd "$ROOT"

TAG="analysis"
STAGES="generalization,pi"
EXP1_TAG=""
EXP2_TAG=""
PI_TAG=""
FROM=""
QUICK=0

usage() { sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --exp1-tag) EXP1_TAG="$2"; shift 2 ;;
    --exp2-tag) EXP2_TAG="$2"; shift 2 ;;
    --pi-tag) PI_TAG="$2"; shift 2 ;;
    --stages) STAGES="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --from) FROM="$2"; shift 2 ;;
    --quick) QUICK=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 2 ;;
  esac
done

if [[ $QUICK -eq 1 ]]; then
  : "${SCOPE:=selected}" "${SCALE_SPLITS:=test_scale_n20_fixed_area test_scale_n20_fixed_density}"
fi
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="python"
SCOPE="${SCOPE:-all}"
ID_SPLITS="${ID_SPLITS:-test_id}"
OOD_SPLITS="${OOD_SPLITS:-test_ood}"
SCALE_SPLITS="${SCALE_SPLITS:-test_scale_n20_fixed_area test_scale_n50_fixed_area test_scale_n100_fixed_area \
test_scale_n20_fixed_density test_scale_n50_fixed_density test_scale_n100_fixed_density}"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT/results}"

if [[ -n "$FROM" ]]; then
  [[ -d "$FROM" ]] || { echo "--from $FROM: no such folder" >&2; exit 2; }
  OUT="$(cd "$FROM" && pwd)"
else
  OUT="$RESULTS_ROOT/analysis/$(date +%Y%m%d-%H%M%S)_$TAG"
fi
mkdir -p "$OUT"
LOG="$OUT/log.txt"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG" >&2; }

COMMON=(--out "$OUT" --results-root "$RESULTS_ROOT")
[[ -n "${DATA_DIR:-}" ]] && COMMON+=(--data-dir "$DATA_DIR")
[[ -n "${DATA_CONFIG:-}" ]] && COMMON+=(--data-config "$DATA_CONFIG")

# Run one Python command with its full output in the log and its progress lines on the terminal.
run_py() {
  local status
  set +e
  "$PYTHON" "$@" 2>&1 | tee -a "$LOG" | { grep --line-buffered -E "^(generalization|pi|  \[)" >&2 || true; }
  status=${PIPESTATUS[0]}
  set -e
  if [[ $status -ne 0 ]]; then
    say "FAILED: $PYTHON $*"
    say "see the end of $LOG"
    return 1
  fi
}

has_stage() { [[ ",$STAGES," == *",$1,"* ]]; }

say "analysis in $OUT: stages $STAGES"

if has_stage generalization; then
  ARGS=(--scope "$SCOPE" --id-splits "$ID_SPLITS" --ood-splits "$OOD_SPLITS" --scale-splits "$SCALE_SPLITS")
  [[ -n "$EXP1_TAG" ]] && ARGS+=(--exp1-tag "$EXP1_TAG")
  [[ -n "$EXP2_TAG" ]] && ARGS+=(--exp2-tag "$EXP2_TAG")
  [[ -n "${HORIZON:-}" ]] && ARGS+=(--horizon "$HORIZON")
  say "generalization: Exp1 ${EXP1_TAG:-newest exp1_*}, Exp2 ${EXP2_TAG:-newest exp2_*}, scope $SCOPE;" \
      "T-ID [$ID_SPLITS], T-OOD [$OOD_SPLITS], T-Scale [$SCALE_SPLITS]"
  run_py -m experiments.analyze generalization "${ARGS[@]}" "${COMMON[@]}"
  say "  -> $OUT/generalization"
fi

if has_stage pi; then
  ARGS=()
  [[ -n "$PI_TAG" ]] && ARGS+=(--pi-tag "$PI_TAG")
  say "pi: Figure 9 from the test sweep of ${PI_TAG:-the newest partially_informed.sh invocation}"
  run_py -m experiments.analyze pi "${ARGS[@]}" "${COMMON[@]}"
  say "  -> $OUT/pi"
fi

say "done: $OUT/index.md (log $LOG)"
}

main "$@"; exit $?
