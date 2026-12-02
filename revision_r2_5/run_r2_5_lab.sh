#!/usr/bin/env bash
# Round 2, R1 Comment 5 -- lab PC runner. Run from the root of nash-depin-e2-v2.
#   bash revision_r2_5/run_r2_5_lab.sh --check   # controls only (~10 min)
#   bash revision_r2_5/run_r2_5_lab.sh           # S1-S3 seeds 10-19 + S4, S5 seeds 0-19; 4 algorithms (~7-8 h, JOBS=12)
# Then: python3 revision_r2_5/r2_5_stats.py revision_r16/results_lab_20261016_115445 <OUT>
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}; JOBS=${JOBS:-12}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT="revision_r2_5/results_lab_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$OUT/logs"
{ hostname; date -Is
  $PY -c "import sys,numpy,torch,scipy;print('python',sys.version.split()[0],'numpy',numpy.__version__,'torch',torch.__version__,'scipy',scipy.__version__)"
  grep -m1 "model name" /proc/cpuinfo || true
  sha256sum revision_r2_5/r2_5_configs.py revision_r2_5/r2_5_stats.py revision_r16/r16_scalability.py \
            nash_depin/environment_mixed.py nash_depin/nash_solver.py nash_depin/nash_agent_e2.py \
            baselines/qmix_baseline.py baselines/vdn_baseline.py config/e2_config.yaml; } | tee "$OUT/env.txt"
$PY revision_r16/r16_scalability.py --check | tee "$OUT/check.txt"
$PY revision_r2_5/r2_5_configs.py --check | tee -a "$OUT/check.txt"
grep -q "FAIL" "$OUT/check.txt" && { echo "CONTROL FAILED -- stop"; exit 1; }
[[ "${1:-}" == "--check" ]] && exit 0
# one job per (scenario, algo, seed); longest first
{ for s in 10 11 12 13 14 15 16 17 18 19; do for algo in nash nash_util qmix vdn; do echo "S1 $algo $s"; done; done
  for s in $(seq 0 19); do for algo in nash nash_util qmix vdn; do echo "S4 $algo $s"; done; done
  for s in 10 11 12 13 14 15 16 17 18 19; do for algo in nash nash_util qmix vdn; do echo "S3 $algo $s"; done; done
  for s in $(seq 0 19); do for algo in nash nash_util qmix vdn; do echo "S5 $algo $s"; done; done
  for s in 10 11 12 13 14 15 16 17 18 19; do for algo in nash nash_util qmix vdn; do echo "S2 $algo $s"; done; done
} > "$OUT/jobs.txt"
echo "$(wc -l < "$OUT/jobs.txt") jobs, $JOBS in parallel; progress: tail -f $OUT/logs/*.log"
# S1-S3 run through the unmodified R1.6 script; S4-S5 through r2_5_configs.py (which imports it)
xargs -P "$JOBS" -L 1 bash -c 'case $1 in S4|S5) SCR=revision_r2_5/r2_5_configs.py;; *) SCR=revision_r16/r16_scalability.py;; esac;
  $0 $SCR --scenario $1 --algo $2 --seeds $3 --out '"$OUT"' >> '"$OUT"'/logs/$1_$2.log 2>&1' "$PY" < "$OUT/jobs.txt"
$PY revision_r2_5/r2_5_stats.py revision_r16/results_lab_20261016_115445 "$OUT" | tee "$OUT/stats.txt"
(cd "$OUT" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
echo "DONE -> $OUT"
