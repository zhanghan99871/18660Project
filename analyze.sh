#!/usr/bin/env bash
# Analysis of finished experiments (design doc §8.2, §8.3; report Figures 4 and 9; loss and success curves).
#
#   ./analyze.sh --exp1-tag exp1_main --exp2-tag exp2_main --exp3-tag exp3_main --pi-tag pi0.2_main
#   ./analyze.sh                                    # the newest exp1_* / exp2_* / exp3_* invocations and PI runs
#   ./analyze.sh --stages progress,timeline         # loss and success along optimization and over an episode
#   ./analyze.sh --stages psweep --pi-tags pi0.5_a,pi0.2_b,pi0.1_c   # success vs the training p
#   ./analyze.sh --quick                            # smoke run: selected runs only, fewer splits and checkpoints
#   ./analyze.sh --from results/analysis/<folder>   # resume or redraw an earlier analysis (cached evaluations)
#
# Stages (--stages, comma-separated, default generalization,progress,timeline,pi,psweep):
#   generalization  every run of the phase1.sh and phase2.sh invocations (each seed and start; SCOPE=selected:
#                   each group's selected run) evaluated on its own training split and on the test splits
#                   $ID_SPLITS (T-ID), $OOD_SPLITS (T-OOD) and $SCALE_SPLITS (T-Scale): the generalization
#                   gap (task loss test - train, success-and-collision-free train - test) per test set, the H3
#                   comparison (multi-map theta_U cell vs single-map H3) and Figure 4 (Fixed-5, Adaptive-25,
#                   Time-25 on T-ID, T-OOD and T-Scale)
#   progress        loss and success of the best-so-far rule along each optimization run, per method: Phase 1
#                   (best rule after k evaluations, $PROGRESS_POINTS checkpoints per run), Phase 2 (the rule at
#                   each validation checkpoint) on $PROGRESS_SPLIT, and Phase 3 (each fine-tuning budget, on the
#                   maps' evaluation episodes); vs evaluations / rollouts and vs wall-clock
#   timeline        loss, success rate and collision-free share over simulation time t in an episode, for each
#                   method's selected rule: Phases 1 and 2 on $TIMELINE_SPLIT, Phase 3 on the test maps
#   pi              Figure 9 from the test sweep of the partially_informed.sh invocation --pi-tag (its test
#                   stage): overall and uninformed arrival vs the tested p for every rule, at T and 2T
#   psweep          success vs the training p across the partially_informed.sh invocations --pi-tags (default:
#                   all; one per training p, their FI controls and FI adaptive baseline as p = 1): every rule
#                   type tested at its own p on $PSWEEP_SPLITS, and Phase 3 on the Exp3 test maps
#
# The stages only read finished runs and never change them. Every evaluation is cached in the analysis
# folder: --from <folder> evaluates only what is missing there (resume) and redraws every figure.
#
# Environment overrides [defaults]:
#   SCOPE [all; selected]  ID_SPLITS [test_id]  OOD_SPLITS [test_ood]
#   SCALE_SPLITS [test_scale_n{20,50,100}_{fixed_area,fixed_density}]
#   PROGRESS_SPLIT [test_id]  PROGRESS_POINTS [10]  TIMELINE_SPLIT [test_id]  PSWEEP_SPLITS [pi_test_id pi_test_ood]
#   HORIZON (override T, quick looks only)  DATA_DIR  DATA_CONFIG  RESULTS_ROOT [results]  PYTHON [.venv/bin/python]
#
# Output: $RESULTS_ROOT/analysis/<timestamp>_<tag>/ (default tag analysis): index.md, log.txt,
# generalization/ (gap.png, gap.md, gap.csv, h3.md, fig4_tests.png), progress/ (progress_phase<k>.png,
# progress.csv), timeline/ (timeline.png, timeline.csv), pi/ (fig9_<split>.png, fig9.csv) and psweep/
# (psweep.png, psweep.csv), each with its cached evaluations. Run it after the phase scripts and
# partially_informed.sh (docs/analysis.md).

set -euo pipefail

# Everything runs inside main(), which bash parses completely before it starts: editing this file
# while a run is in progress cannot change what that run executes.
main() {
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"        # the project root (this script lives there)
cd "$ROOT"

TAG="analysis"
STAGES="generalization,progress,timeline,pi,psweep"
EXP1_TAG=""
EXP2_TAG=""
EXP3_TAG=""
PI_TAG=""
PI_TAGS=""
FROM=""
QUICK=0

usage() { sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --exp1-tag) EXP1_TAG="$2"; shift 2 ;;
    --exp2-tag) EXP2_TAG="$2"; shift 2 ;;
    --exp3-tag) EXP3_TAG="$2"; shift 2 ;;
    --pi-tag) PI_TAG="$2"; shift 2 ;;
    --pi-tags) PI_TAGS="$2"; shift 2 ;;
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
  : "${PROGRESS_POINTS:=4}"
fi
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="python"
SCOPE="${SCOPE:-all}"
ID_SPLITS="${ID_SPLITS:-test_id}"
OOD_SPLITS="${OOD_SPLITS:-test_ood}"
SCALE_SPLITS="${SCALE_SPLITS:-test_scale_n20_fixed_area test_scale_n50_fixed_area test_scale_n100_fixed_area \
test_scale_n20_fixed_density test_scale_n50_fixed_density test_scale_n100_fixed_density}"
PROGRESS_SPLIT="${PROGRESS_SPLIT:-test_id}"
PROGRESS_POINTS="${PROGRESS_POINTS:-10}"
TIMELINE_SPLIT="${TIMELINE_SPLIT:-test_id}"
PSWEEP_SPLITS="${PSWEEP_SPLITS:-pi_test_id pi_test_ood}"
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
  "$PYTHON" "$@" 2>&1 | tee -a "$LOG" \
    | { grep --line-buffered -E "^(generalization|progress|timeline|pi|psweep)|^  (\[|phase)" >&2 || true; }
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

# the Exp1 / Exp2 / Exp3 tags of the progress and timeline stages
TAGS=()
[[ -n "$EXP1_TAG" ]] && TAGS+=(--exp1-tag "$EXP1_TAG")
[[ -n "$EXP2_TAG" ]] && TAGS+=(--exp2-tag "$EXP2_TAG")
[[ -n "$EXP3_TAG" ]] && TAGS+=(--exp3-tag "$EXP3_TAG")
H=()
[[ -n "${HORIZON:-}" ]] && H=(--horizon "$HORIZON")

if has_stage progress; then
  say "progress: loss and success along optimization; Phases 1-2 on $PROGRESS_SPLIT, $PROGRESS_POINTS checkpoints"
  run_py -m experiments.analyze progress --split "$PROGRESS_SPLIT" --points "$PROGRESS_POINTS" "${TAGS[@]}" \
    "${H[@]}" "${COMMON[@]}"
  say "  -> $OUT/progress"
fi

if has_stage timeline; then
  say "timeline: loss and success over simulation time; Phases 1-2 on $TIMELINE_SPLIT, Phase 3 on its test maps"
  run_py -m experiments.analyze timeline --split "$TIMELINE_SPLIT" "${TAGS[@]}" "${H[@]}" "${COMMON[@]}"
  say "  -> $OUT/timeline"
fi

if has_stage pi; then
  ARGS=()
  [[ -n "$PI_TAG" ]] && ARGS+=(--pi-tag "$PI_TAG")
  say "pi: Figure 9 from the test sweep of ${PI_TAG:-the newest partially_informed.sh invocation}"
  run_py -m experiments.analyze pi "${ARGS[@]}" "${COMMON[@]}"
  say "  -> $OUT/pi"
fi

if has_stage psweep; then
  ARGS=(--splits "$PSWEEP_SPLITS")
  [[ -n "$PI_TAGS" ]] && ARGS+=(--pi-tags "$PI_TAGS")
  [[ -n "$EXP3_TAG" ]] && ARGS+=(--exp3-tag "$EXP3_TAG")
  say "psweep: success vs the training p across ${PI_TAGS:-every partially_informed.sh invocation}"
  run_py -m experiments.analyze psweep "${ARGS[@]}" "${H[@]}" "${COMMON[@]}"
  say "  -> $OUT/psweep"
fi

say "done: $OUT/index.md (log $LOG)"
}

main "$@"; exit $?
