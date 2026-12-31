#!/bin/bash
# build_unity.sh — 이 클론의 C# 으로 Unity 실행 파일을 만들고, 지금 학습 설정대로 움직이는지 검사한다 (2026-12-31).
# 학습·평가가 안 돌 때 Windows DESKTOP Git Bash 한 줄(Mac 도 됨):
#   bash /c/work/DT_Vessel_v3/Python/fidelity/build_unity.sh
# 장면·배 모양·프로젝트 설정은 Dropbox 의 Unity 프로젝트에서 읽어 오고, C# 은 이 클론 것을 쓴다.
# 빌드는 Dropbox 밖 작업 폴더(WORK)에서 한다. Dropbox 에는 결과 글 한 장만 남긴다(runs/2026-12-31_unity_build/).
# 결과 = $WORK/build/<커밋>/ (실행 파일 + build.log). 지우는 명령 없음. 다시 돌려도 됨(바뀐 것만 새로 만듦).
# 바꿀 수 있는 값: VESSEL_UNITY_SRC · VESSEL_UNITY_WORK · VESSEL_UNITY_EXE · VESSEL_PY
set -u
cd "$(dirname "$0")/../.." || exit 1                       # 저장소 루트 = Unity 의 Assets/Scripts 자리
stop() { echo "★멈춤: $*"; exit 1; }
SRC=${VESSEL_UNITY_SRC:-$HOME/Dropbox/Private_Paper_Project/0702_NewVessel}
[ -f "$SRC/Assets/Scenes/Simulation.unity" ] || stop "Unity 프로젝트 없음($SRC) — VESSEL_UNITY_SRC=<폴더> 를 앞에 붙일 것"
# 배 모양이 없으면 배 없는 실행 파일이 만들어지고, Unity 가 그것을 저장해 두고 다음 빌드에도 씀 → 시작 전에 멈춤
find "$SRC/Assets" -name Warship_1.fbx | grep -q . || stop "배·목표점 모양 없음 — 에셋 스토어 자료 'Free Low Poly Vehicle' 폴더를 $SRC/Assets/Prefabs/ 에 먼저 넣을 것(브랜치 unity 의 README '빠진 것')"
V=$(sed -n 's/^m_EditorVersion: *//p' "$SRC/ProjectSettings/ProjectVersion.txt" | tr -d '\r')
case "$(uname -s)" in
  Darwin) U=/Applications/Unity/Hub/Editor/$V/Unity.app/Contents/MacOS/Unity; W=/tmp/vessel_unity; P=
          TARGET=-buildOSXUniversalPlayer; APP=Vessel_MLAgent.app; native() { printf '%s' "$1"; } ;;
  *)      U="/c/Program Files/Unity/Hub/Editor/$V/Editor/Unity.exe"; W=/c/work/VesselUnity
          P=$HOME/AppData/Local/Programs/Python/Python310/python.exe
          TARGET=-buildWindows64Player; APP=Vessel_MLAgent.exe; native() { cygpath -w "$1"; }
          _busy=$(powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object -ExpandProperty CommandLine" 2>/dev/null \
            | grep -c "vessel_gym_train\|eval_ckpt\|eval_scripted\|dagger_init\|comm_codec\|eval_mean")
          [ "${_busy:-0}" -eq 0 ] || stop "학습·평가 python ${_busy}개 도는 중 — 그것들은 그대로 두고 이 스크립트만 끝냄" ;;
esac
U=${VESSEL_UNITY_EXE:-$U}; W=${VESSEL_UNITY_WORK:-$W}; PY=${VESSEL_PY:-$P}
[ -x "$U" ] || stop "Unity $V 없음($U) — VESSEL_UNITY_EXE=<Unity 실행 파일> 을 앞에 붙일 것"
[ -x "$PY" ] || stop "python 없음($PY) — VESSEL_PY=<python 경로> 를 앞에 붙일 것"
case "$W" in "$SRC"|"$SRC"/*|"$PWD"|"$PWD"/*) stop "작업 폴더가 프로젝트 안($W)" ;; esac

# ── 1 재료 복사 ──
TAG=$(git rev-parse --short HEAD)$([ -z "$(git status --porcelain -- '*.cs')" ] || echo _edited)
OUT=$W/build/$TAG; mkdir -p "$OUT" "$W/proj/Assets/Scripts" || exit 1
echo "[1/3] 재료 복사 · Unity $V · C# $TAG · 작업 폴더 $W"
cp -R "$SRC/Packages" "$SRC/ProjectSettings" "$W/proj/" || stop "복사 실패(Packages·ProjectSettings)"
for d in "$SRC"/Assets/*; do                              # C# 과 분석 그림 폴더는 빼고 복사
  case "${d##*/}" in Scripts|Analysis_*) continue ;; esac
  cp -R "$d" "$W/proj/Assets/" || stop "복사 실패(${d##*/})"
done
git ls-files -- '*.cs' '*.cs.meta' Agent.meta Management.meta Navigation.meta | tar -cf - -T - | tar -xf - -C "$W/proj/Assets/Scripts" \
  || stop "복사 실패(C#)"

# ── 2 실행 파일 ── (성공 = 종료 코드 0 + 기록의 'Result: Success'. 바뀐 것이 없으면 파일 시각은 그대로일 수 있음)
T0=$(date +%s); : > "$OUT/build.log"
echo "[2/3] 실행 파일 만들기 시작 $(date '+%H:%M:%S') — 처음 한 번은 자료를 새로 읽느라 더 걸림"
"$U" -batchmode -nographics -quit ${VESSEL_UNITY_ARGS:-} -projectPath "$(native "$W/proj")" $TARGET "$(native "$OUT/$APP")" -logFile "$(native "$OUT/build.log")"
RC=$?
if [ $RC -ne 0 ] || [ ! -e "$OUT/$APP" ] || ! grep -q "Build Finished, Result: Success" "$OUT/build.log"; then
  grep -E "error CS|Error building|Build Finished|Aborting batchmode|[Nn]o valid Unity|another Unity instance" "$OUT/build.log" | sort -u | head -12
  stop "실행 파일을 못 만듦(종료 코드 $RC) — 전체 기록 $OUT/build.log"
fi
echo "      $(( $(date +%s) - T0 ))초 · $(native "$OUT/$APP")"

# ── 3 검사 ── (Unity 와 말하는 공개 패키지는 작업 폴더에만 둠 = 학습용 python 은 안 바뀜)
if [ ! -d "$W/mla/PIL" ]; then
  "$PY" -m pip install -q --no-deps --disable-pip-version-check --ignore-requires-python --target "$(native "$W/mla")" mlagents-envs==1.1.0 \
    && "$PY" -m pip install -q --no-deps --disable-pip-version-check --only-binary=:all: --target "$(native "$W/mla")" \
         protobuf==3.20.3 grpcio cloudpickle filelock pyyaml "setuptools<81" pillow || stop "연결 패키지 설치 실패(실행 파일은 만들어짐)"
fi
R=$SRC/runs/2026-12-31_unity_build; mkdir -p "$R"; R=$R/$(date '+%m%d_%H%M%S')_$(uname -s | cut -c1-5)_$TAG.txt
echo "[3/3] 검사 — 배 16척을 실제로 움직여 Python 시뮬레이터와 비교"
export PYTHONPATH=$(native "$W/mla") PYTHONIOENCODING=utf-8 PYTHONUTF8=1 OMP_NUM_THREADS=2
{ echo "$(date '+%F %T') · $(uname -s) · C# $TAG · Unity $V · $(native "$OUT/$APP")"
  "$PY" -u -W ignore Python/fidelity/unity_build_check.py "$(native "$OUT/$APP")" "$@"; } 2>&1 \
  | grep --line-buffered -v '^\[UnityMemory\]\|^ *"memorysetup\|_posix.cc' | tee "$R"      # Unity·연결 패키지의 잡다한 줄은 뺌
RC=${PIPESTATUS[0]}
echo "결과 글 = $R"
exit $RC
