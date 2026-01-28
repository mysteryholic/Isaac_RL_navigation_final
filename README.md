# Isaac Sim 강화학습 네비게이션 프로젝트

이 프로젝트는 **Isaac Sim**, **ROS2 Humble**, **TD3**를 사용하여 강화학습(RL) 기반의 네비게이션 시스템을 구현한 것입니다.
로봇이 장애물을 피하며 동적인 목표 지점에 도달하도록 학습합니다. 특히 **안정적인 주행**과 **동적 장애물 회피**에 중점을 두었습니다.

## 주요 기능 및 개선 사항

- **안정적인 주행**: 급격한 가속과 미끄러짐을 방지하기 위해 속도 제한 및 마찰력 튜닝 적용
- **동적 장애물**: 물리 법칙에 기반하여 움직이며, 로봇과 상호작용 (밀리거나 회피)
- **후진 금지**: 로봇이 목표를 향해 전진만 하도록 제어 (최저 속도 0)
- **검증 모드**: 첫 번째 에피소드에서는 학습 없이 목표로 직행하여 시스템 정상 작동 확인

## 사전 요구 사항

- **OS**: Ubuntu 22.04
- **Isaac Sim**: 2023.1.0 이상
- **ROS2 Humble**: 설치 및 환경 설정 완료
- **Python 3.10**: Isaac Sim 내장 Python 사용

## 프로젝트 구조

```
rl_navigation2/
├── configs/
│   └── config.yaml          # 통합 설정 파일 (환경, 로봇, 학습 파라미터)
├── scripts/
│   ├── train.py             # 메인 학습 스크립트
│   ├── test_goal_arrival.py # 목표 도달 테스트 스크립트
│   └── path_visualization.py # 경로 시각화 유틸리티
├── src/
│   ├── agents/
│   │   └── td3_agent.py     # TD3 알고리즘
│   ├── env/
│   │   └── isaac_env.py     # Isaac Sim 환경 (물리, 장애물, 보상)
│   └── ...
└── usd/
    └── train_model.usd      # 로봇 USD 모델
```

## 실행 방법

> **주의**: 모든 스크립트는 반드시 **Isaac Sim의 Python**(`python.sh`)으로 실행해야 합니다.

### 1. 학습 실행 (GUI 모드)

로봇의 움직임을 직접 보면서 학습합니다.

```bash
cd /home/kang/rl_navigation2
~/.local/share/ov/pkg/isaac-sim-4.2.0/python.sh scripts/train.py --config configs/config.yaml
```

### 2. 목표 도달 테스트 (검증용)

강화학습 없이 로봇이 목표까지 제대로 갈 수 있는지 테스트합니다.

```bash
~/.local/share/ov/pkg/isaac-sim-4.2.0/python.sh scripts/test_goal_arrival.py
```

### 3. TensorBoard 모니터링

학습 진행 상황(보상, 충돌률, 성공률)을 실시간으로 확인합니다.

```bash
tensorboard --logdir /home/kang/rl_navigation2/runs
```

## 설정 가이드 (`configs/config.yaml`)

이 파일에서 대부분의 파라미터를 조절할 수 있습니다.

```yaml
env:
  # 로봇 속도 (안정적인 주행을 위해 낮게 설정)
  max_linear_vel: 0.05   # m/s (최대 선속도)
  max_angular_vel: 0.3   # rad/s (최대 각속도)
  velocity_smoothing: 0.95 # 속도 변화를 부드럽게 (0.0~1.0, 클수록 부드러움)
  fixed_linear_vel: 0.03  # 고정 전진 속도 (단일 액션 모드 시)

  # 장애물 설정
  obstacles:
    static_count: 2
    dynamic_count: 1
    dynamic_speed: 0.1    # 동적 장애물 속도 (m/s)

  # 물리 설정 (미끄러짐 방지)
  physics:
    robot_friction: 1.5   # 로봇 휠 마찰계수 (높을수록 덜 미끄러짐)
    obstacle_friction: 0.1 # 장애물 마찰계수 (낮을수록 잘 밀림)
```

## 문제 해결 (Troubleshooting)

### 1. 로봇이 너무 미끄러지거나 제어가 안 됨

- `config.yaml`에서 `robot_friction` 값을 높이세요 (예: 2.0).
- `max_linear_vel`과 `max_angular_vel`을 줄이세요.
- `velocity_smoothing`을 높여 급격한 움직임을 방지하세요.

### 2. 동적 장애물이 움직이지 않음

- 장애물이 너무 무겁거나 마찰이 클 수 있습니다.
- `config.yaml`에서 `obstacle_friction`을 낮추고(0.1 이하), `dynamic_speed`를 확인하세요.
- 로그에 `[IsaacEnv] 동적 장애물 생성...` 메시지가 뜨는지 확인하세요.

### 3. TensorBoard 로그가 안 보임

- 로그 경로가 절대 경로로 설정되어 있는지 확인했습니다.
- `/home/kang/rl_navigation2/runs` 폴더를 확인하세요.
- 이전 로그와 꼬였다면 `runs` 폴더를 삭제하고 다시 시작하세요.

### 4. Physics scenes stepping 에러

- 물리 시뮬레이션 타임스텝이 일치하지 않아 발생하는 문제입니다.
- 코드에서 `CreateTimeStepsPerSecondAttr`로 고정하여 해결했습니다.

## 라이선스

MIT License
