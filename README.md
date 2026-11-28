# Autonomous Driving 2026 | SkyBridge Short

**SUMO 기반 동인천–청라하늘대교 자율주행 의사결정 학습 및 POMDP 주행 데이터 수집**

본 프로젝트는 실제 도로 구조를 반영한 SUMO 시뮬레이션에서 자율주행 차량이 주변 교통 상황에 따라 가감속 및 차로 변경을 결정하도록 학습하는 것을 목표로 한다. 모방학습(Behavior Cloning, BC) 기반 정책을 PPO(Proximal Policy Optimization)로 미세조정하고, 주행 과정에서 관측·행동·보상·환경 상태·종료 이벤트를 기록하여 의사결정의 원인과 결과를 분석할 수 있도록 구성하였다.

- 대상 경로: 동인천 → 송림오거리 → 북항고가 → 청라하늘대교 → 영종 분기 직전 (약 14.4 km)
- 기본 제출 모델: `results/ppo_v5_cycle/best_model.pt`
- 정책 입력: 65차원 부분관측(v5), 출력: 2차원 행동
- 기본 평가: 40개 에피소드, 완주율 85%, 충돌률 15%, 시간초과율 0%
- 데이터 수집 목표: 10,000,000 transition (완료 여부는 별도 수집 결과로 확인)
- 배포본: 2026-11-28 정리본 `SkyBridge_Short_release.zip`

## 목차

1. [연구 배경 및 목표](#1-연구-배경-및-목표)
2. [도로 환경과 교통 시나리오](#2-도로-환경과-교통-시나리오)
3. [환경 및 POMDP 정의](#3-환경-및-pomdp-정의)
4. [관측 공간](#4-관측-공간-observation)
5. [행동 공간 및 제어](#5-행동-공간-및-제어-action)
6. [보상 설계](#6-보상-설계-reward)
7. [학습 방법](#7-학습-방법)
8. [평가 결과](#8-평가-결과)
9. [데이터셋 설계 및 수집](#9-데이터셋-설계-및-수집)
10. [설치 및 실행](#10-설치-및-실행)
11. [파일 구조](#11-파일-구조)
12. [한계 및 후속 연구](#12-한계-및-후속-연구)

## 1. 연구 배경 및 목표

도심 교차로에서는 주변 차량의 접근 속도, 신호, 우선권에 따라 감속·정차·진입 시점을 판단해야 한다. 고가도로와 교량에서는 상대적으로 높은 속도에서 앞차와의 간격을 유지하고 합류 차량 및 느린 차량에 대응해야 한다. 동일한 차량이라도 도로 구간과 교통 상황에 따라 최적의 행동은 달라진다.

본 프로젝트의 핵심은 이러한 상황을 별도의 시나리오 선택 규칙으로 분리하는 대신 하나의 학습 정책이 관측 정보를 기반으로 가감속과 차로 변경을 결정하도록 하는 것이다. 구체적인 연구 질문은 다음과 같다.

| 의사결정 문제 | 관찰할 행동 | 분석할 정보 |
|---|---|---|
| 비보호 좌회전 | 교차 차량 접근 시 감속·대기·진입 | 교차 차량 ETA, 우선권, 속도, 충돌 |
| 도심 합류 | 합류 차량과의 간격 조절 | 상대속도, 차로 연결성, TTC |
| 고속 추종 및 추월 | 차간거리 유지 또는 차로 변경 | 앞뒤 차량 거리, 상대속도, 차로 변경 명령 |
| 주행 효율 | 불필요한 정차 및 반복 차로 변경 억제 | 속도, 주행 시간, 보상, 행동 변화 |

위 항목은 연구 및 분석 목표이며, 모든 상황에서 성공적인 행동이 학습되었다는 의미는 아니다.

## 2. 도로 환경과 교통 시나리오

### 2.1 경로 구성

기존 동인천–인천공항 T1 경로에서 시내 및 고속 주행 특성을 모두 포함하는 앞쪽 구간을 선정하였다. 제출본의 기본 평가 목적지는 인천공항 터미널이 아니라 영종 분기 직전이다.

| 구간 | 거리 | 특징 |
|---|---|---|
| 동인천–북항고가 진입 | 0–3.0 km | 송림오거리 비보호 좌회전(약 1.5 km), 샛골로 합류(약 1.9 km), 북항고가 진입 합류 |
| 북항고가–영종 분기 직전 | 3.0–14.4 km | 고가 합류, 청라하늘대교(약 9.1–12.5 km), 제한속도 100 km/h의 3차로 고속 구간 |

경로 지도는 ZIP 내부 `short_route_map.png`에서 확인할 수 있다. 시작 edge는 `1372899800#1`, 종료 edge는 `948396574#0`이다. 설정은 `env/road_config.py`의 `ROUTE_PRESETS`에서 관리한다.

### 2.2 배경 교통

- `rush`: 출근 시간대 교통 흐름. 시간대별 유입 수요 및 교차·합류 교통을 구성한다.
- `normal`: 시간에 따라 변하지 않는 일반 교통 흐름. 배경 차량 중 10%는 느린 차량으로 구성되어 추종·추월 상황을 제공한다.
- `DONGINCHEON_AREA_SCALE`: 동인천–송림오거리·샛골로 일부 흐름의 배율을 변경할 수 있다. 전체 교통량을 일괄 축소하는 설정은 아니다.
- `--hv-mix`: 선택적으로 Krauss, IDM, EIDM, ACC 배경 차량 모델을 혼합할 수 있다. 기본 평가에서는 사용하지 않았다.

교통량을 낮추는 실험은 의사결정 난이도의 변화에 대한 민감도 확인이며, 낮은 교통량에서의 성능을 기본 조건 성능으로 대체하지 않는다. 실제 주변 차량 interaction의 충분성은 별도 통계로 확인할 필요가 있다.

## 3. 환경 및 POMDP 정의

SUMO와 TraCI를 사용하여 Gymnasium 환경을 구성한다. 정책은 전체 시뮬레이터 상태를 직접 입력받지 않고 제한된 범위의 관측을 이용하므로 주행 문제를 부분관측 마르코프 의사결정 과정(POMDP)으로 다룬다.

| 요소 | 정의 |
|---|---|
| State $s_t$ | 시뮬레이터에서 기록한 자차 및 주변 차량의 절대 상태 정보(전체 시뮬레이터 상태의 일부) |
| Observation $o_t$ | 정책에 입력되는 정규화된 65차원 부분관측 |
| Action $a_t$ | 가감속 및 차로 변경을 나타내는 2차원 정책 출력 |
| Reward $r_t$ | 주행 효율, 차간거리, 충돌, 도착 및 학습 전용 shaping 항 |
| Transition | SUMO 교통 동역학과 차량 행동에 의해 발생하는 다음 상태 및 관측 |
| Discount factor | PPO 학습 시 0.995 |

시뮬레이션 step은 0.5초이며 최대 5,000 step(2,500초)을 허용한다. 자차 ID는 `car0`이며 출근길 설정에서 시뮬레이션 시각 4,500초(08:00)에 출발한다. 충돌·도착 등은 `terminated`, 최대 step 도달은 `truncated`로 구분한다.

## 4. 관측 공간 (Observation)

기본 제출 모델은 `dongincheon-obs65-v5`를 사용한다. v5는 기존 42차원 관측에 합류 및 교차로 판단을 위한 23차원을 추가한 구조이다. 차량 감지와 교차 차량 감지 범위는 100 m, 신호 및 양보 연결 접근 감지 범위는 150 m, 분기 안내 범위는 300 m로 설정한다.

### 4.1 기본 관측 (42차원)

| 인덱스 (0부터 시작) | 차원 | 내용 |
|---|---:|---|
| 0 | 1 | 자차 속도 |
| 1–10 | 10 | 주변 5개 차로 앞차의 거리 및 상대속도 |
| 11–16 | 6 | 좌·현재·우 차로 뒤차의 거리 및 상대속도 |
| 17–21 | 5 | 주변 차로의 물리적 연결성 및 차로 끝까지 거리 |
| 22–24 | 3 | 제한속도, 다음 신호까지 거리, 신호 상태 |
| 25–28 | 4 | 양보 연결까지 거리, 우선권, 교차 차량 감지 및 ETA |
| 29–34 | 6 | 분기까지 거리, 진행 방향 및 램프 정보 |
| 35–39 | 5 | 예정 경로를 따라 통과할 수 있는 차로 연결 정보 |
| 40–41 | 2 | 현재 차로 앞차의 근거리 간격 및 역 TTC |

### 4.2 v5 확장 관측 (23차원)

| 인덱스 | 차원 | 내용 |
|---|---:|---|
| 42–47 | 6 | 좌측 차로 차량의 방향지시등, 앞뒤 TTC, 두 번째 뒤차 거리·상대속도 |
| 48–53 | 6 | 우측 차로 동일 정보 |
| 54 | 1 | 현재 차로 종료까지 예상 시간 |
| 55 | 1 | 앞차 가속도 |
| 56 | 1 | 동일 차로 뒤차 역 TTC |
| 57–58 | 2 | 직전 차로 변경 방향 및 마지막 변경 이후 경과 시간 |
| 59 | 1 | 자차가 양보 연결에 도달할 예상 시간 |
| 60–62 | 3 | 두 번째·세 번째 교차 차량 ETA 및 교차 차량 수 |
| 63–64 | 2 | 목표 차로까지 필요한 변경 수 및 변경당 남은 거리 |

TTC(Time To Collision)는 접근하는 차량 사이의 간격을 접근 상대속도로 나눈 예상 충돌 시간이다. 코드에서는 역 TTC를 정규화하여 위험도를 표현한다. 교차로에서는 ETA(Time of Arrival)를 활용해 교차 차량과 자차의 접근 관계를 관측한다.

관측 버전은 체크포인트 및 데이터에 기록된다. v3/v4(42차원), v5(65차원), v6(129차원)는 서로 다른 입력 규격이므로 임의로 혼용하지 않는다. 본 제출 모델의 v5 외 다른 관측 버전에 대한 성능은 보고하지 않는다.

**수업 지침 관련 유의점:** 인덱스 35–39, 63–64는 예정 경로에 대한 세부 차로 정보도 포함한다. 교수님의 세밀한 차선 안내 금지 지침과의 부합 여부가 확인되지 않았으며, 해당 특성을 제거한 정책의 재학습 및 비교가 후속 검증 과제이다.

## 5. 행동 공간 및 제어 (Action)

정책은 연속값 $a_t=[a_{accel},a_{lane}]$을 출력한다. 두 값의 범위는 [-1, 1]이다.

| 행동 | 값 | 적용 |
|---|---|---|
| 가감속 | -1 ~ 1 | 최대 감속 4.5 m/s², 최대 가속 2.6 m/s² 기준으로 변환 |
| 우측 차로 변경 | -1 ~ -0.5 | 오른쪽 한 차로 |
| 차로 유지 | -0.5 < 값 < 0.5 | 현재 차로 유지 |
| 좌측 차로 변경 | 0.5 ~ 1 | 왼쪽 한 차로 |

가속도 명령을 0.5초 간격으로 속도에 반영하고 물리적 속도 범위로 제한한다. 차로 변경 명령의 유지 시간은 1초이다.

```text
SUMO 환경 → 부분관측(65D) → BC 초기화 PPO → 가감속 / 차로 변경(2D)
                                             │                 │
                                             │        차로 변경 안전 게이트
                                             └─────────┬───────┘
                                                       ↓
                                                SUMO 차량 제어
                                                       ↓
                                             다음 관측 및 보상
```

### 5.1 안전 기능 및 제어의 범위

정책 실행 시 SUMO 기본 속도·차로 변경 안전 보조 비트는 비활성화한다(기본 `speedMode=96`, `laneChangeMode=0`). 종방향 감속 및 가속 결정은 정책이 담당한다. 다만 수업 원본 기반의 차로 변경 안전 게이트는 활성화되어 있으며 다음 조건을 검사한다.

| 설정 | 기본값 |
|---|---:|
| 최소 앞차 간격 | 3 m |
| 최소 뒤차 간격 | 3 m |
| 앞차 시간 여유 계수 | 0.15 s |
| 뒤차 시간 여유 계수 | 0.3 s |
| 접근 위험 확인 시간 | 0.6 s |
| 출발 후 차로 변경 보호 구간 | 60 m |

차로 변경이 불가능하거나 간격이 불충분한 경우 명령이 실행되지 않을 수 있다. 따라서 본 정책은 모든 행동이 제한 없이 적용되는 완전 무보조 정책이라고 주장하지 않는다. 코드 주석에는 수업 원본 안전장치 사용에 대한 조교 확인이 기록되어 있으나, 최종 제출 기준과의 부합 여부는 별도 확인이 필요하다. `--sumo-safety` 옵션은 비교용이며 기본 공식 평가에는 사용하지 않는다.

충돌은 `--collision.mingap-factor 0` 설정에 따라 실제 차체 접촉 기준으로 집계한다.

## 6. 보상 설계 (Reward)

기본 보상은 안전한 도착과 주행 효율을 함께 고려한다. 미세조정 학습에서는 충돌과 도착에 대한 보상 가중치를 조정하고, TTC·경로 진행·급격한 행동 변화에 대한 shaping을 추가하였다.

### 6.1 환경 보상과 학습 보상의 구분

| 항목 | 기본 환경 / 평가·수집 | PPO 미세조정 학습 설정 | 목적 |
|---|---:|---:|---|
| 속도 보상 가중치 | +0.1 | +0.1 | 제한속도 범위 내 주행 효율 |
| 근거리 간격 감점 | -0.1 | -0.1 | 앞차와 6 m 미만 접근 억제 |
| 충돌 | -5 | -20 | 충돌 회피 |
| 도착 | +2 | +10 | 목적지 도달 |
| 막힘 감점 | -0.05 | -0.05 | 느린 앞차 뒤 장시간 정체 억제 |
| 기본 차로 변경 감점 | 0 | 0 | 초기 차로 변경 학습을 지나치게 억제하지 않음 |
| 기본 무효 행동 감점 | 0 | 0 | 기본 설정 |

막힘 감점은 같은 차로 앞차가 20 m 이내이고 자차 속도가 제한속도의 70% 미만인 상황에서 적용한다. 이는 특정 차로 변경을 강제하지 않고 정체 상황에서 벗어나는 행동의 학습 신호를 제공하기 위한 것이다.

### 6.2 학습 전용 reward shaping

| 항목 | 가중치 | 의미 |
|---|---:|---|
| TTC 위험 | 0.3 | 정규화 위험 기준 0.25 초과 시 감점 |
| 경로 potential | 0.5 | 경로상 진행에 유리한 차로 이동 유도 |
| 가감속 출력 변화 | 0.01 | 직전 가감속 출력과의 급격한 차이 억제 |
| 차로 변경 | 0.02 | 실제 적용된 불필요한 차로 변경 억제 |
| 불필요한 정차 | 0.05 | 앞차·적색 신호·교차 차량 등의 정차 사유가 없는 상황에서 정차 억제 |

별도로 학습 중 장시간 정체 처리 설정(`stall_steps=400`, `stall_penalty=10`)을 사용한다. shaping은 `train_ppo_bc.py`에서 학습 시 적용되며 최종 데이터 수집 스크립트는 기본 `REWARD`를 사용한다. 따라서 저장된 `reward`와 학습 당시의 shaped reward를 동일하다고 해석하지 않는다. 경로 potential 또한 교수님의 세밀한 차로 안내 제한과 관련하여 검토할 필요가 있다.

## 7. 학습 방법

### 7.1 BC 기반 PPO

BC는 시범 주행의 관측과 행동 관계를 학습하여 초기 정책을 구성한다. PPO 미세조정에서는 이 초기 정책 계열을 이용해 환경과 상호작용하며 누적 보상을 개선한다. 코드에는 시범 데이터 수집, BC 학습, DAgger 수집, PPO 미세조정 모듈이 포함된다. 다만 DAgger가 최종 체크포인트 개선에 기여한 정도는 배포된 기록만으로 정량화할 수 없다.

기본 모델 `ppo_v5_cycle`은 `ppo_v5_r1/best_model.pt`에서 미세조정을 시작한 것으로 설정 파일에 기록되어 있다. 해당 초기 체크포인트 및 원본 BC 데이터는 배포본에 포함되지 않으므로 최초 학습 전체를 동일하게 재현할 수는 없다. 제공된 최종 모델의 평가와 추가 미세조정은 가능하도록 파일을 구성하였다.

### 7.2 구간 순환 학습

| 구간 | 범위 | 학습 대상 |
|---|---|---|
| 1 | 0–4.8 km | 송림오거리 좌회전, 샛골로, 북항 합류 |
| 2 | 4.3–12.5 km | 북항고가 및 청라하늘대교 |
| 3 | 9.1–14.4 km | 청라하늘대교 및 고속 3차로 |

`--scenario segments --segment-cycle` 설정은 업데이트마다 구간을 순환하며 학습하도록 구성한다. 단축 경로 설정에서 이 학습의 평가는 14.4 km 전체 경로를 대상으로 한다. 구간 사이를 일부 중첩하여 경계에서 발생하는 의사결정도 포함하도록 하였다.

### 7.3 기본 제출 모델 학습 설정

출처: `results/ppo_v5_cycle/config.json`

| 하이퍼파라미터 | 값 |
|---|---:|
| 병렬 워커 | 8 |
| 워커당 rollout step | 2,048 |
| 최대 업데이트 | 40 |
| Critic warm-up | 3 |
| Actor learning rate | 1e-5 |
| Critic learning rate | 3e-4 |
| PPO epoch | 5 |
| Minibatch size | 256 |
| Discount factor (gamma) | 0.995 |
| GAE lambda | 0.95 |
| PPO clipping epsilon | 0.1 |
| Value loss coefficient | 0.5 |
| BC coefficient (initial/final) | 1.0 / 1.0 |
| Max gradient norm | 0.5 |
| Target KL | 0.02 |
| Initial log std | -2.3 |
| Evaluation interval | 3 updates |
| 학습 중 평가 에피소드 | 24 |
| 학습 중 평가 시작 seed | 3000 |
| Train seed | 100000 |
| Early stopping patience | 4 |
| Rollback drop | 0.15 |
| Device | CUDA |

최대 업데이트 수는 설정상 상한이며 실제 수행량은 `training_log.csv`에서 확인해야 한다.

## 8. 평가 결과

### 8.1 기본 제출 모델의 전체 단축 경로 평가

`ppo_v5_cycle/best_model.pt`를 대상으로 seed 5000–5039의 40개 에피소드를 평가한 저장 결과이다. 기본 안전 게이트를 사용하며 SUMO 추가 안전 보조 옵션은 사용하지 않는다.

| 교통 조건 | 완주 (회/율) | 충돌 (회/율) | 시간초과 | 평균 속도 (m/s) | 평균 차간거리 (m) | 평균 차로 변경 |
|---|---:|---:|---:|---:|---:|---:|
| 출근길 기본 | 34 / 85% | 6 / 15% | 0% | 14.13 | 32.52 | 4.70 |
| 출근길 + 동인천 일부 흐름 50% | 35 / 87.5% | 5 / 12.5% | 0% | 14.57 | 32.68 | 4.73 |
| 출근길 + 동인천 일부 흐름 30% | 33 / 82.5% | 7 / 17.5% | 0% | 14.56 | 32.74 | 4.60 |

| 교통 조건 | 평균 return | 평균 step | 평균 주행 시간 (초) |
|---|---:|---:|---:|
| 출근길 기본 | 114.29 | 1918.68 | 959.34 |
| 동인천 일부 흐름 50% | 120.51 | 1902.20 | 951.10 |
| 동인천 일부 흐름 30% | 117.43 | 1812.65 | 906.33 |

평균 주행 시간은 실패 에피소드까지 포함한 평균 step에 0.5초를 곱한 값으로, 성공 차량만의 평균 도착 시간은 아니다. 충돌률과 완주율은 전체 평가 에피소드 수를 분모로 계산한다.

기본 교통 조건에서는 충돌 6건이 앞쪽 도심·합류 구간에 집중되었다. 에피소드별 기록에는 seed 5004, 5005, 5008, 5012, 5014, 5034에서 충돌이 기록되어 있다. 배포본 README에 따르면 고가·교량·고속 구간의 충돌은 없었다. 이는 해당 평가 표본에 대한 결과이며 모든 교통 조건에서 안전함을 의미하지 않는다.

교통량을 줄여도 충돌률이 단조롭게 감소하지 않았다. 교차 차량 도착 시점과 간격 변화가 행동에 미친 영향을 검토할 필요가 있으며, 40회 표본만으로 교통량 변화의 인과 효과를 확정할 수는 없다.

일반 교통(normal)의 1회 평가도 요약 CSV에 완주 1회, 충돌 0회로 기록되어 있으나 표본이 한 개이며 해당 상세 CSV는 배포본에 없으므로 주요 성능 비교에서는 제외한다.

### 8.2 추가 미세조정 모델

`results/ppo_short_dong1/best_model.pt`는 북항 합류 직후까지의 약 4.8 km 구간에 대한 추가 학습 결과이다. 학습 중 평가 로그에는 40회 기준 충돌률 10% 및 별도 확인 평가 5%가 기록되어 있다. 이후 업데이트에서 확인 평가 충돌률이 22.5%로 상승한 기록도 존재한다. 해당 수치를 14.4 km 최종 평가 성능으로 제시하지 않는다. 전체 경로 독립 평가 기록이 있는 `ppo_v5_cycle`을 기본 제출 모델로 사용한다.

평가 원본:
- `results/eval_summary.csv`
- `results/ppo_v5_cycle/eval/` (40회 평가 상세 CSV 3개)
- `results/ppo_v5_cycle/training_log.csv`, `eval_log.csv`
- `results/ppo_short_dong1/training_log.csv`, `eval_log.csv`

## 9. 데이터셋 설계 및 수집

### 9.1 목표 및 저장 방식

목표는 10^7개의 transition을 수집하는 것이다. 한 transition은 한 에피소드의 0.5초 제어 step에 대응하며, 에피소드 수와 동일하지 않다. 배포 ZIP에는 최종 수집 데이터 자체가 포함되어 있지 않으므로 현재 문서에서 수집 완료를 주장하지 않는다.

`collect_final_dataset.py`는 체크포인트를 CPU에서 로드하고 deterministic 정책으로 추론하며 워커별로 독립된 SUMO 환경을 실행한다. 기본 10개 에피소드씩 압축 NPZ 샤드로 기록한다. 워커는 할당량에 도달하더라도 진행 중인 에피소드를 끝까지 저장하므로 실제 transition 수는 요청값보다 많을 수 있다.

### 9.2 주요 칼럼

| 칼럼 | 의미 / 형식 |
|---|---|
| `episode`, `t`, `seed` | 에피소드 ID, 내부 step, SUMO seed |
| `sim_time` | 행동 적용 후 SUMO 시각(s) |
| `observation`, `next_observation` | 현재 및 다음 부분관측(각 65차원) |
| `action_raw` | 정책의 원시 2차원 행동 |
| `action_accel_raw`, `action_lane_change_raw` | 가감속·차로 변경 raw 값 |
| `action_lane_change` | 양자화 명령(-1/0/+1) |
| `action_lane_change_applied` | 차로 변경 명령 적용 여부 |
| `action_lane_change_status` | 명령 처리 결과 코드 |
| `action_valid` | 행동 라벨 유효 여부 |
| `reward` | 기본 환경 보상 |
| `terminated`, `truncated` | 환경 종료, 시간 제한 종료 여부 |
| `event_collided`, `event_arrived` | 충돌 및 도착 이벤트 |
| `event_lane_before`, `event_lane_after` | 행동 전후 차로 번호 |
| `state_*`, `next_state_*` | 현재 및 다음 환경 상태 기록 |
| `detected_count` | 관측 시점 감지 차량 수 |
| `detected_xy`, `detected_offsets` | 가변 길이 감지 차량 좌표 및 인덱스 |

`action_lane_change_status` 코드는 0: 유지, 1: 명령 전달, 2: 위험 간격, 3: 목표 차로 없음, 4: 교차로 내부, 5: 목표 차로 진입 불가, 6: TraCI 오류, 7: expert를 의미한다. 명령 전달 여부와 실제 차로 번호 변화를 구분하여 분석한다.

### 9.3 State와 Observation의 구분

정책 입력에는 제한된 부분관측을 사용하지만 분석용 State에는 SUMO의 절대 좌표 및 도로 관련 정보를 별도로 기록한다.

| 상태 그룹 | 기록 항목 (`state_` 및 `next_state_` 공통) |
|---|---|
| 자차 | `ego_alive`, `ego_x`, `ego_y`, `ego_heading`, `ego_speed`, `ego_accel` |
| 도로 및 차로 | `ego_lane_index`, `ego_lane_count`, `ego_in_junction`, `ego_route_index`, `ego_lane_pos`, `ego_lane_length`, `ego_distance`, `ego_route_remaining`, `ego_speed_limit` |
| 신호 | `tls_present`, `tls_distance`, `tls_red`, `tls_yellow`, `tls_green` |
| 동일 차로 앞뒤 차량 | `leader_present`, `leader_gap`, `leader_speed`, `follower_present`, `follower_gap`, `follower_speed` |
| 주변 차량 | `vehicles_within_100m`, `nb_valid`, `nb_x`, `nb_y`, `nb_speed`, `nb_heading`, `nb_distance`, `nb_same_road`, `nb_lane_offset` |

주변 차량 정보는 반경 100 m 내 가까운 순으로 최대 8대까지 고정 배열로 저장한다. 신호 상태는 문자열 대신 빨강·노랑·초록 3개 숫자형 칼럼으로 분리한다. 자차가 사라진 종료 상태는 `ego_alive`로 구분한다. 도로 전체의 연결 구조와 형상을 정확히 복원하려면 저장된 State뿐 아니라 배포된 SUMO 네트워크 파일도 함께 활용해야 한다. 샤드 메타데이터에는 관측 버전 및 교통 프로필 등의 문자열도 포함될 수 있다.

### 9.4 데이터 저장 구조

```text
data/final_dataset_pc5/
├── shards/
│   ├── w00_0000.npz
│   ├── w00_0001.npz
│   └── ...
├── columns.csv
└── preview.csv
```

`columns.csv`에는 칼럼명, dtype, shape, 단위, 의미 및 수업 항목이 기록된다. `preview.csv`는 첫 샤드의 최대 200개 scalar transition 미리보기이며 전체 데이터 파일이 아니다.

### 9.5 5대 PC 분산 수집 계획

| PC | 시작 seed | 목표 transition | 저장 폴더 |
|---|---:|---:|---|
| PC1 | 200000 | 2,000,000 | `data/final_dataset_pc1` |
| PC2 | 300000 | 2,000,000 | `data/final_dataset_pc2` |
| PC3 | 400000 | 2,000,000 | `data/final_dataset_pc3` |
| PC4 | 500000 | 2,000,000 | `data/final_dataset_pc4` |
| PC5 | 600000 | 2,000,000 | `data/final_dataset_pc5` |
| 합계 | — | 10,000,000 | — |

현재 스크립트의 episode ID는 `worker_id * 1_000_000 + local_episode`, seed는 `base_seed + episode`이다. 서로 다른 PC에서 episode ID와 샤드 파일명이 중복되므로 병합 시 PC별 디렉터리를 유지하고 `(pc_id, episode)` 또는 검증된 고유 seed로 식별해야 한다. seed 중복도 실제 수집 결과를 기반으로 검사한다. 위 계획은 실행 예시이며 완료 기록이 아니다. 43차원 등 다른 관측 버전 또는 다른 모델로 수집한 데이터는 동일 정책의 데이터인 것처럼 병합하지 않는다.

### 9.6 데이터 로드 및 검증 예시

```python
from pathlib import Path
import numpy as np

root = Path('data')
total = 0
collisions = arrivals = timeouts = episodes = 0
for pc in range(1, 6):
    folder = root / f'final_dataset_pc{pc}' / 'shards'
    for path in sorted(folder.glob('*.npz')):
        with np.load(path, allow_pickle=False) as d:
            n = len(d['t'])
            assert d['observation'].shape == (n, 65)
            assert d['next_observation'].shape == (n, 65)
            assert d['action_raw'].shape == (n, 2)
            assert len(d['detected_offsets']) == n + 1
            assert d['detected_offsets'][-1] == len(d['detected_xy'])
            assert str(d['obs_version'].item()) == 'dongincheon-obs65-v5'
            assert str(d['policy'].item()) == 'ppo_bc'
            total += n
            collisions += int(np.sum(d['event_collided']))
            arrivals += int(np.sum(d['event_arrived']))
            timeouts += int(np.sum(d['truncated']))
            episodes += int(np.sum(d['terminated'] | d['truncated']))
print('transitions:', total, 'episodes:', episodes)
if episodes:
    print('collision rate:', collisions / episodes * 100)
    print('arrival rate:', arrivals / episodes * 100)
    print('timeout rate:', timeouts / episodes * 100)
```

위 코드는 README에서 제안하는 기본 점검 예시이며 배포본에 포함된 별도 병합 프로그램은 아니다. 완전한 에피소드, 중복 seed, 모델 파일 동일성, 교통 설정 및 파일 손상 여부를 추가로 확인한다. 실제 수집 충돌률은 40회 평가 충돌률과 다를 수 있다.

## 10. 설치 및 실행

### 10.1 환경 구성 (Windows PowerShell 예시)

SUMO 및 Python 환경이 필요하다. Python 3.12 64bit는 권장 예시이며 배포본에서 특정 Python/SUMO 버전을 고정하고 검증한 것은 아니다. ZIP 파일을 먼저 압축 해제하고 내부의 `SkyBridge_Short_release` 폴더에서 실행한다.

```powershell
 git clone https://github.com/jeongyeon0212/Autonomous-Driving-2026.git
 cd Autonomous-Driving-2026
 Expand-Archive .\SkyBridge_Short_release.zip -DestinationPath .
 cd .\SkyBridge_Short_release
 python -m venv .venv
 .\.venv\Scripts\python.exe -m pip install --upgrade pip
 .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

SUMO는 [공식 사이트](https://sumo.dlr.de/docs/Downloads.php)에서 설치한다. 아래 경로는 예시이며 설치 위치에 맞게 변경한다.

```powershell
$env:SUMO_HOME = 'C:\Program Files (x86)\Eclipse\Sumo'
$env:Path = "$env:SUMO_HOME\bin;$env:Path"
sumo --version
.\.venv\Scripts\python.exe -c "import torch, gymnasium, numpy; print(torch.__version__)"
.\.venv\Scripts\python.exe -c "import env; import traci; print('TraCI OK')"
```

`requirements.txt`에는 gymnasium, numpy, tensorboard, torch가 정의되어 있다. Windows에서 `shm.dll` / WinError 126이 발생하는 경우 [Microsoft Visual C++ Redistributable x64](https://aka.ms/vc14/vc_redist.x64.exe) 설치 또는 복구 및 PyTorch 설치 상태를 확인한다. 데이터 수집은 CPU 추론으로 구현되어 있으며 GPU 학습용 PyTorch 환경과 구분할 수 있다.

### 10.2 기본 평가 재현

```powershell
$env:DONGINCHEON_OBS_VERSION = 'v5'
$env:DONGINCHEON_ROUTE = 'bridge'
$env:DONGINCHEON_TRAFFIC = 'rush'
$env:DONGINCHEON_AREA_SCALE = '1'
$env:DONGINCHEON_CITY_SCALE = '1'
$env:DONGINCHEON_HOTSPOT_SCALE = '1'
.\.venv\Scripts\python.exe test.py results\ppo_v5_cycle\best_model.pt --episodes 40 --seed 5000 --traffic-profile rush-hour --nogui --episode-details
```

GUI에서 한 에피소드 확인:

```powershell
.\.venv\Scripts\python.exe test.py results\ppo_v5_cycle\best_model.pt --episodes 1 --seed 5000 --traffic-profile rush-hour --episode-details
```

동인천 일부 교통 흐름 50% 조건 재현:

```powershell
$env:DONGINCHEON_AREA_SCALE = '0.5'
.\.venv\Scripts\python.exe test.py results\ppo_v5_cycle\best_model.pt --episodes 40 --seed 5000 --traffic-profile rush-hour --nogui --episode-details
$env:DONGINCHEON_AREA_SCALE = '1'
```

### 10.3 시험 수집 및 본 수집

평가와 동일한 `bridge`, `rush`, v5 환경 변수를 사용한다. `random` 프로필은 필요한 도로망 및 교통 파일이 ZIP에 포함되어 있지 않으므로 사용하지 않는다.

```powershell
.\.venv\Scripts\python.exe collect_final_dataset.py --model results\ppo_v5_cycle\best_model.pt --transitions 1000 --workers 1 --seed 900000 --traffic-profile rush-hour --out-dir data\smoke_test
```

시험 수집 결과와 저장된 NPZ를 확인한 후 PC5의 본 수집을 실행한다.

```powershell
.\.venv\Scripts\python.exe collect_final_dataset.py `
  --model results\ppo_v5_cycle\best_model.pt `
  --transitions 2000000 `
  --workers 10 `
  --seed 600000 `
  --traffic-profile rush-hour `
  --out-dir data\final_dataset_pc5
```

PC1~4는 표의 seed와 출력 폴더만 변경한다. 기존 샤드가 있는 출력 경로에 대한 재실행은 현재 코드에서 거부된다. 중단 시 기존 데이터를 보존하고 다른 출력 폴더 및 중복되지 않는 seed를 사용해 추가 수집 계획을 세운다.

### 10.4 추가 PPO 학습 예시

```powershell
.\.venv\Scripts\python.exe train_ppo_bc.py --bc-model results\ppo_v5_cycle\best_model.pt --out-dir results\ppo_new --scenario segments --segment-cycle --workers 6 --updates 30 --eval-every 3 --eval-episodes 40 --patience 4 --device cuda --train-seed 400000
```

위 명령은 기존 체크포인트에서 추가 학습하는 예시이다. CUDA 환경이 필요하며, 기본 제출 모델의 원래 학습 과정과 동일하다는 의미는 아니다. 환경 변수는 현재 PowerShell 창에만 적용된다. cmd를 사용하는 경우 `set DONGINCHEON_OBS_VERSION=v5`와 같은 문법을 사용한다.

### 10.5 주요 환경 변수

| 변수 | 지원 값 및 의미 |
|---|---|
| `DONGINCHEON_ROUTE` | `bridge`(기본), `bukhang`, `full`; 기본 결과는 bridge만 해당 |
| `DONGINCHEON_TRAFFIC` | `rush`(기본), `normal` |
| `DONGINCHEON_AREA_SCALE` | 동인천 일부 흐름 배율, 기본 1 |
| `DONGINCHEON_CITY_SCALE` | 전체 시내 흐름 배율, 기본 1 |
| `DONGINCHEON_HOTSPOT_SCALE` | 실패 다발 구간 흐름 배율, 기본 1 |
| `DONGINCHEON_OBS_VERSION` | 제출 모델은 `v5` 사용; 모델 평가 시 저장 버전 참조 |

## 11. 파일 구조

```text
SkyBridge_Short_release/
├── README.md
├── requirements.txt
├── short_route_map.png
├── test.py                    # 모델 평가 및 CSV 기록
├── train.py                   # 기본 PPO 학습
├── train_bc.py                # BC 학습
├── train_ppo_bc.py            # BC 초기화 PPO 미세조정
├── collect_pomdp_data.py      # 시범 주행 수집
├── collect_dagger.py          # DAgger 데이터 수집
├── collect_final_dataset.py   # 최종 transition 수집
├── algorithms/                # BC, PPO, PPOFromBC 구현
├── utils/                     # 버퍼, 네트워크, 로깅, 평가
├── env/
│   ├── mdp_config.py          # 관측·행동·보상 설정
│   ├── road_config.py         # 경로 및 교통 설정
│   ├── sumo_env.py            # SUMO/Gymnasium 환경
│   ├── generate_rush_hour.py  # 출근길 교통 생성
│   └── sumo/                  # 도로망, 경로, 교통 및 SUMO 설정
├── data/traffic/rush_hour_flows.csv
└── results/
    ├── eval_summary.csv
    ├── ppo_v5_cycle/          # 기본 제출 모델 및 학습·평가 기록
    └── ppo_short_dong1/       # 도심 집중 추가 학습 모델
```

배포본은 실행과 평가에 필요한 파일을 중심으로 구성했다. 원본 OSM, 원본 도로망, random 교통 전용 파일, 원본 BC 학습 데이터, 일부 중간 체크포인트 및 이전 국소 시나리오 파일은 포함하지 않았다. 따라서 기본 출근길 단축 경로 평가를 우선 사용한다.

## 12. 한계 및 후속 연구

1. **도심 교차로 안전성:** 기본 40회 평가에서 충돌 6건이 발생하였다. 교차 차량 ETA와 자차의 감속·진입 결정, TTC 및 충돌 직전 관측 변화를 분석할 필요가 있다.
2. **수업 제어 규칙:** 수업 원본 기반 차로 변경 게이트와 세부 경로 차로 정보의 허용 범위를 확인해야 한다. 해당 정보를 제거하거나 게이트를 비활성화할 경우 동일한 정책 성능을 보장할 수 없으며 별도 학습과 평가가 필요하다.
3. **교통 상호작용 검증:** 관측 차량 수, 앞차 존재 비율, 교차 차량 접근 시 감속·정차 비율, 차로 변경 요청·거절·실제 실행 비율 등을 수집 데이터로 정량화할 필요가 있다.
4. **평가 일반화:** 40회 표본과 특정 경로에서 얻은 결과이므로 다양한 seed 및 교통 조건에서 추가 평가할 필요가 있다. 다른 경로, 충돌 판정 및 안전 설정의 성능과 직접 비교하지 않는다.
5. **데이터 수집 검증:** 10^7 transition 달성 여부 및 실제 충돌률, 에피소드 완전성, 중복 seed, 모델·관측 버전 일관성을 최종 수집 기록으로 확인해야 한다.
6. **재현 범위:** 최종 모델 평가와 추가 학습을 위한 코드와 모델은 제공되지만 최초 BC부터의 완전한 학습 재현에 필요한 모든 데이터와 중간 모델은 포함되지 않는다.

## 참고 자료

- [수업 GitHub: Artificial Intelligence and Control for Autonomous Driving](https://github.com/bmil-ssu/Artificial-Intelligence-and-Control-for-Autonomous-Driving)
- [프로젝트 컨설팅 FAQ](https://github.com/bmil-ssu/Artificial-Intelligence-and-Control-for-Autonomous-Driving/blob/main/project_materials/7_Project_Consulting.md)
- [SUMO Documentation](https://sumo.dlr.de/docs/)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)

본 문서의 성능 수치는 배포본에 포함된 평가 CSV와 학습 설정을 기준으로 정리하였다. 실제 재실행 결과는 환경 및 라이브러리 버전에 따라 달라질 수 있다.
