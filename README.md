# DT_Vessel Unity 프로젝트 (브랜치 `unity`)

- Unity 프로젝트 전체(장면·배·설정·코드)가 들어 있는 브랜치임
- 코드는 `feat/fig1-latent` 와 같은 것이 `Assets/Scripts/` 에 들어 있음. 다른 점은 아래 '뺀 코드' 뿐임

## 여는 법

1. Unity **6000.2.8f1** 설치
2. 받기: `git clone -b unity https://github.com/DragonTrainerTristana/DT_Vessel.git`
3. Unity Hub → Add → 받은 폴더 → `Assets/Scenes/Simulation.unity`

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

## 공개로 바꾸기 전에

- 배 · 목표점 모양(`Assets/Prefabs/Free Low Poly Vehicle`)은 에셋 스토어 자료임. 약관상 원본 파일을 공개 저장소에 둘 수 없음
- 파일을 지워도 옛 기록에 남음 → 공개할 때는 이 브랜치를 빼거나 새 저장소를 만들 것

## 안 올린 것

- 9월 분석 그림(`Assets/Analysis_m1_20260901`): 무너진 시드를 다른 시드로 바꿔 그린 그림이라 뺌
- Unity 가 다시 만드는 파일(`Library` 등)

## 뺀 코드

실측이 아닌 값이 섞였거나 확인이 안 된 옛 코드는 이 브랜치에 없음. 원본은 브랜치 `feat/fig1-latent` 에 남아 있음. 이 코드로 만든 옛 그림은 근거로 쓸 수 없음.

| 뺀 것 (`Assets/Scripts/` 아래) | 이유 |
|---|---|
| `Python/_archive/2026-09/` 전체 (옛 그림 · 분석 60개) | 실측이 아닌 값이 섞여 있음. 지금 쓰는 곳 없음 |
| `Python/plotting/` 의 8월 그림 코드 12개 | 곡선을 15M 에서 자름. 16M 까지 그리면 Fig1 · Fig5 의 순서가 뒤바뀜 |
| `Navigation/VesselAutoPilot.cs` 의 통신 모드 | 학습이 아니라 사람이 정한 값으로 움직임. 켜는 곳 없었음 |

## 코드 갱신

`feat/fig1-latent` 가 바뀌면 이 브랜치에서 한 줄:

```bash
git fetch origin && git merge -X subtree=Assets/Scripts origin/feat/fig1-latent
```
