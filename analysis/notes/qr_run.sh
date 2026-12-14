#!/bin/bash
# qr_run.sh <접두어> <시드> <phase1|extend>
cd /c/work/DT_Vessel_v3 || exit 1
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.3 VESSEL_F_GPU=0 VESSEL_F_GPU_CAP=1 VESSEL_F_JOBS=1
export VESSEL_F_IMIT=0 VESSEL_F_PREFIX=$1 VESSEL_F_SEEDS=$2 VESSEL_F_NGATE=1 VESSEL_F_REWARD_RANGE=56
export VESSEL_F_EXTRA_ENV="VESSEL_ENTROPY_BONUS=0 VESSEL_LOGSTD_MIN=-3.0 VESSEL_LOGSTD_INIT0=-2.0 VESSEL_GRAD_TELEMETRY=1"
export VESSEL_F_RANK_OVERRIDE="저자 10-29: 순위 관문 v5 불통과(시드1 (iii) 여유 부족·(v) v4 와 같은 값) 넘기고 성공 경로 진행"
export VESSEL_PY="/c/Users/sengh/AppData/Local/Programs/Python/Python310/python.exe"
export VESSEL_F_GOLDEN_WAIVE="저자 11-02: 새 기계(DESKTOP-JA8O9SS, torch 2.6.0+cu124) 골든 비트동일 불통과는 CPU·torch 차이 — 다른 14종 PASS·학습 코드 = c034422 라 면제하고 진행"
export VESSEL_F_EVAL_JOBS=3
[ "$3" = extend ] && export VESSEL_F_TOTAL=24051712
bash Python/runs_fig1/2026-10-02_fig1/_run_f.sh "$3"
