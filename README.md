# DT_Vessel Unity 프로젝트 (브랜치 `unity`)

- Unity 프로젝트 전체(장면·배·설정·코드)가 들어 있는 브랜치임
- 코드는 `feat/fig1-latent` 와 같은 것이 `Assets/Scripts/` 에 들어 있음. 다른 점은 아래 '뺀 코드' 뿐임

## 여는 법

1. Unity **6000.2.8f1** 설치
2. 받기: `git clone -b unity https://github.com/DragonTrainerTristana/DT_Vessel.git`
3. 배·목표점 모양 넣기: 아래 '빠진 것' 1번. **안 넣으면 빌드는 되지만 배와 목표점이 없음**
4. Unity Hub → Add → 받은 폴더 → `Assets/Scenes/Simulation.unity`

## 실행 파일 만들고 검사하기

받은 폴더에서 한 줄(Windows Git Bash · Mac). 학습·평가가 안 돌 때만.

```bash
VESSEL_UNITY_SRC="$PWD" bash Assets/Scripts/Python/fidelity/build_unity.sh
```

- 끝에 `판정: 통과` 가 나와야 함. 검사 내용은 `Assets/Scripts/Python/fidelity/README.md`
- Mac 은 앞에 `VESSEL_PY=<python 경로>` 를 붙임

## 폴더

| 폴더 | 내용 |
|---|---|
| `Assets/Scenes/` | `Simulation.unity` = 쓰는 장면 · `WorldMap.unity` = 빌드에서 꺼 둔 장면 |
| `Assets/Prefabs/` | 배(`Vessel/`) · 색(`Colors/`) |
| `Assets/Scripts/` | C#(`Agent/` `Management/` `Navigation/`) · 학습 코드(`Python/`) |
| `Assets/Settings/` · `ProjectSettings/` · `Packages/` | 화면 · 프로젝트 · 패키지 설정 |

## 빠진 것

1. **배·목표점 모양**: 에셋 스토어 무료 자료 `Free Low Poly Vehicle` 2.00. 약관상 원본 파일을 공개 저장소에 못 올림
   - 받는 곳: https://assetstore.unity.com/packages/3d/vehicles/free-low-poly-vehicle-265813 (지금 이름 Free Stylized Vehicle)
   - 원래 프로젝트가 있으면 `Assets/Prefabs/Free Low Poly Vehicle` 폴더를 같은 자리에 복사해도 됨
   - 실제로 쓰는 것은 `Models/Warship_1.fbx`(배) · `Models/Ballon_1.fbx`(목표점) 둘
   - 이 자료 없이 Unity 창에서 이미 빌드했으면, 자료를 넣고 `Library/PlayerDataCache` 폴더를 지운 뒤 다시 빌드. 안 지우면 Unity 가 저장해 둔 '배 없는 결과'를 또 씀
2. 학습된 모델(`.onnx`), 분석 그림, Unity 가 다시 만드는 파일(`Library` 등)

## 뺀 코드

숫자를 지어내거나 고친 코드, 그리고 깨끗한지 확실하지 않은 코드는 이 브랜치에 없음. 원본은 브랜치 `feat/fig1-latent` 에 남아 있음. 이 코드로 만든 옛 그림은 근거로 쓸 수 없음.

| 뺀 것 (`Assets/Scripts/` 아래) | 이유 |
|---|---|
| `Python/_archive/2026-09/` 전체 (옛 그림 · 분석 60개) | 통신 배가 이기게 값을 고치거나 지어낸 코드가 섞여 있음 |
| `Python/plotting/` 의 8월 그림 코드 12개 | 곡선을 15M 에서 자름. 16M 까지 그리면 Fig1 · Fig5 의 순서가 뒤바뀜 |
| `Navigation/VesselAutoPilot.cs` 의 통신 모드 | 통신 배가 부드럽게 돌도록 사람이 값을 정해 둔 것. 켜는 곳은 없었음 |

## 코드 갱신

`feat/fig1-latent` 가 바뀌면 이 브랜치에서 한 줄:

```bash
git fetch origin && git merge -X subtree=Assets/Scripts origin/feat/fig1-latent
```
