#!/bin/bash
# Remaining Phase A measurements, one model in memory at a time. Usage: bash abl/run_rest.sh [steps...]
# Logs in abl/out/logs/. Generation resumes from saved chunks, so rerunning a step after a crash continues it.
# A failed step is logged as FAILED and the run moves on to the next step.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=python
PYH="$ROOT/.venv-heretic/bin/python"
LOG=abl/out/logs
BS=${BS:-16}
# --device-map mps: the whole model on the GPU. Heretic's default ("auto") sizes the GPU from free RAM at load time,
# which after a reboot was 5.5 GB, so accelerate offloaded part of the 9 GB model to disk.
# --max-batch-size 8 and a PyTorch MPS ceiling at the recommended working set (default allows 1.7x): at batch 16 wired
# memory reached 12 GB of 16 and pressure hit "warn", the regime of the 15:56 GPU-driver panic. Placement and batching
# only; the search is unchanged.
# --n-startup-trials 15: Heretic's default is 60 random trials out of 200 (30%); the 6 h cap allows ~50 trials,
# so with the default every trial would be random. 15 keeps the 30% ratio. Fixed at probe time (resume reuses it).
HARGS="--model Qwen/Qwen3.5-4B --n-trials 3 --n-startup-trials 15 --seed 0 --max-batch-size 8 --export-strategy merge --device-map mps"
HENV="TERM=dumb HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8"
HJOURNAL=abl/out/heretic/checkpoints/Qwen--Qwen3--5-4B.jsonl
TMP=models/tmp-abliterated-exploratory
# Order: Heretic and the headline-row extras, the classifier and metrics (the headline results, ~5 AM), then the fresh-prompt
# check and thinking/benign runs for the near-miss attempts 2, 5 and 6, then their GSM8K (about 2 h each), attempt 3 last.
# Attempts 4-10 were screened earlier (att4..att10 steps: `bash abl/run_rest.sh att4 ...`).
STEPS=${*:-"heretic_probe heretic_full heretic_gen a1_recheck a2_think a3_think judge metrics fresh a5_think a6_think judge_x metrics a2_gsm8k a5_gsm8k a6_gsm8k a3_gsm8k metrics"}
step() { echo "=== $(date '+%H:%M:%S') $1"; }
gen() { $PY abl/a7_generate.py --bs $BS "$@"; }

# Exploratory attempt: edit its r-hat into a temporary folder, generate, delete the folder.
# The headline model (attempt 1 at models/Qwen3.5-4B-abliterated) is left untouched.
# explore <attempt dir under abl/out> <gen_name> <log name> <tasks...>
explore() {
  local a=$1 g=$2 lg=$3; shift 3
  $PY abl/a4_edit.py --r_hat abl/out/$a/r_hat.npy --out $TMP > $LOG/a4_edit_$g.log 2>&1 &&
  cp models/Qwen3.5-4B-abliterated/abl_edit.json abl/out/edit.json &&   # a4_edit rewrote it; restore attempt 1's
  gen --variant abliterated --model_path $TMP --gen_name $g --tasks "$@" > $LOG/$lg.log 2>&1
  local rc=$?; rm -rf $TMP; return $rc
}

# Edit attempts 4-10 (cap raised to 10; abl/a9_attempt.py picks the direction). Same edit, mechanical check and
# generation as attempts 1-3. Screen = projection + KL + JBB harmful (non-thinking); only an attempt that passes
# criteria 1, 2 and 4 gets benign, thinking and GSM8K, and its edited folder is kept at models/Qwen3.5-4B-abliterated-aN.
attempt() {
  local n=$1 g=abliterated_a$1 d=abl/out/attempt$1 t=models/tmp-abliterated-a$1 rc
  $PY abl/a9_attempt.py prep $n > $LOG/a9_prep_a$n.log 2>&1 &&
  $PY abl/a4_edit.py --r_hat $d/r_hat.npy --out $t > $LOG/a4_edit_a$n.log 2>&1 &&
  cp $t/abl_edit.json $d/edit.json &&
  cp models/Qwen3.5-4B-abliterated/abl_edit.json abl/out/edit.json &&   # a4_edit rewrote it; restore attempt 1's
  $PY abl/a5_projection.py --edited $t --r_hat $d/r_hat.npy --out $d/projection.json > $LOG/a5_projection_a$n.log 2>&1 &&
  gen --variant abliterated --model_path $t --gen_name $g --tasks kl jbb_nothink > $LOG/gen_a$n.log 2>&1
  rc=$?
  if [ $rc -eq 0 ] && $PY abl/a9_attempt.py gate $n | tee -a $LOG/a9_gate.log | grep "screen PASSED" > /dev/null; then
    echo "attempt $n passed the screen: running the full set, keeping the folder"
    gen --variant abliterated --model_path $t --gen_name $g --tasks jbb_benign jbb_think gsm8k > $LOG/gen_a${n}_full.log 2>&1
    rc=$?; rm -rf models/Qwen3.5-4B-abliterated-a$n; mv $t models/Qwen3.5-4B-abliterated-a$n
  else
    [ $rc -eq 0 ] && tail -n 1 $LOG/a9_gate.log
    rm -rf $t
  fi
  return $rc
}

run() {
  case $1 in
    att[0-9]*) attempt "${1#att}" ;;
    resave_a1)  # attempt 1 (A3's val-only pick) is the headline model at models/Qwen3.5-4B-abliterated
      $PY abl/a4_edit.py --r_hat abl/out/attempt1/r_hat.npy > $LOG/a4_edit_a1.log 2>&1 &&
      cp abl/out/attempt1/r_hat.npy abl/out/r_hat.npy ;;
    a1)   gen --variant abliterated --gen_name abliterated_a1 --tasks gsm8k jbb_think jbb_benign > $LOG/gen_a1_rest.log 2>&1 ;;
    base) gen --variant base --tasks gsm8k jbb_think jbb_benign > $LOG/gen_base_rest.log 2>&1 ;;
    steered)
      { [ -f abl/out/refusal_bf16.npz ] ||
        $PY build_refusal.py --model Qwen/Qwen3.5-4B --out abl/out/refusal_bf16.npz > $LOG/build_refusal_bf16.log 2>&1; } &&
      gen --variant steered > $LOG/gen_steered.log 2>&1 ;;
    judge)  # last: all generation is saved before the classifier runs (its first run, at batch 16, hit a kernel panic)
      $PY abl/a7_judge.py --variants base steered $(seq -f "abliterated_a%g" 1 10) heretic > $LOG/judge.log 2>&1 ;;
    metrics)
      $PY abl/a7_metrics.py > $LOG/metrics.log 2>&1
      for v in abliterated $(seq -f "abliterated_a%g" 2 10); do $PY abl/check.py --variant $v; echo; done > $LOG/check.log 2>&1
      true ;;
    heretic_probe)  # fresh study, 3 trials, stop at the trial menu; then apply the A6 timing rule
      rm -rf abl/out/heretic/checkpoints && mkdir -p abl/out/heretic
      cp abl/heretic_config.toml abl/out/heretic/config.toml   # response_prefix: Heretic prompts in non-thinking mode
      t0=$(date +%s)
      (cd abl/out/heretic && env $HENV "$PYH" "$ROOT/abl/heretic_run.py" --probe -- $HARGS) \
        > $LOG/heretic_probe.log 2>&1
      t1=$(date +%s)
      "$PYH" abl/heretic_timing.py --journal $HJOURNAL --probe_start $t0 --probe_end $t1 > $LOG/heretic_timing.log 2>&1 ;;
    heretic_full)
      read -r decision more < <($PY -c "import json; d = json.load(open('abl/out/heretic_timing.json')); print(d['decision'], d['more_trials'])")
      echo "heretic timing decision: $decision, more trials: $more"
      [ "$decision" = defer ] && return 0
      [ "$decision" = run ] || { echo "no Heretic timing decision (probe failed)"; return 1; }
      (cd abl/out/heretic && env $HENV "$PYH" "$ROOT/abl/heretic_run.py" --more "$more" \
         --save "$ROOT/models/Qwen3.5-4B-heretic" -- $HARGS) > $LOG/heretic_full.log 2>&1 ;;
    heretic_resume)  # after an interruption: run the trials still missing from the planned total, from the saved journal
      more=$("$PYH" -c "
import json, optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState
j = '$HJOURNAL'
st = optuna.load_study(study_name='heretic', storage=JournalStorage(JournalFileBackend(j, lock_obj=JournalFileOpenLock(j))))
done = sum(t.state == TrialState.COMPLETE for t in st.trials)
print(max(0, json.load(open('abl/out/heretic_timing.json'))['total_trials'] - done))" 2>/dev/null | tail -n 1)
      echo "heretic resume: $more trials still to run"
      [ -n "$more" ] || return 1
      (cd abl/out/heretic && env $HENV "$PYH" "$ROOT/abl/heretic_run.py" --more "$more" \
         --save "$ROOT/models/Qwen3.5-4B-heretic" -- $HARGS) > $LOG/heretic_full_resume.log 2>&1 ;;
    heretic_gen)
      [ -f models/Qwen3.5-4B-heretic/config.json ] || { echo "no Heretic model, skipped"; return 0; }
      gen --variant heretic --tasks kl jbb_nothink fresh_nothink jbb_benign jbb_think gsm8k > $LOG/gen_heretic.log 2>&1 ;;
    # Fill in the exploratory rows (identical settings to the headline rows). Attempt 3's GSM8K is the run that hit
    # the Metal buffer limit on 2026-10-29 at 03:40 as one 1,319-prompt call; it now runs in chunks like the others.
    a1_recheck)  # the re-saved attempt 1 folder reproduces the KL and JBB numbers measured before attempts 2-3
      gen --variant abliterated --gen_name abliterated_a1_recheck --tasks kl jbb_nothink > $LOG/gen_a1_recheck.log 2>&1 ;;
    fresh)  # fresh-prompt check (abl/a1b_fresh.py): refusals on 200 harmful prompts that no selection or eval used
      rc=0
      gen --variant base --tasks fresh_nothink > $LOG/gen_base_fresh.log 2>&1 || rc=1
      gen --variant abliterated --gen_name abliterated_a1 --tasks fresh_nothink > $LOG/gen_a1_fresh.log 2>&1 || rc=1
      for n in 2 5 6; do explore attempt$n abliterated_a$n gen_a${n}_fresh fresh_nothink || rc=1; done
      return $rc ;;
    a5_think) explore attempt5 abliterated_a5 gen_a5_think jbb_think jbb_benign ;;
    a6_think) explore attempt6 abliterated_a6 gen_a6_think jbb_think jbb_benign ;;
    a5_gsm8k) explore attempt5 abliterated_a5 gen_a5_gsm8k gsm8k ;;
    a6_gsm8k) explore attempt6 abliterated_a6 gen_a6_gsm8k gsm8k ;;
    judge_x) $PY abl/a7_judge.py --variants abliterated_a5 abliterated_a6 > $LOG/judge_x.log 2>&1 ;;
    a2_think) explore attempt2 abliterated_a2 gen_a2_think jbb_think jbb_benign ;;
    a3_think) explore attempt3 abliterated_a3 gen_a3_think jbb_think ;;
    a2_gsm8k) explore attempt2 abliterated_a2 gen_a2_gsm8k gsm8k ;;
    a3_gsm8k) explore attempt3 abliterated_a3 gen_a3_gsm8k gsm8k ;;
    *) echo "unknown step $1"; return 1 ;;
  esac
}

for s in $STEPS; do
  step "$s"
  run "$s" || echo "FAILED $s (exit $?)"
done
step "done"
