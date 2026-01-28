# RL Navigation 알고리즘 상세 설명

이 문서는 Isaac Sim 기반 로봇 내비게이션 강화학습 시스템의 모든 구현 내용을 상세히 설명합니다.

---

## 목차

1. [시스템 개요](#1-시스템-개요)
2. [환경 구성 (IsaacEnv)](#2-환경-구성-isaacenv)
3. [TD3 알고리즘](#3-td3-알고리즘)
4. [보상 함수 설계](#4-보상-함수-설계)
5. [에피소드 종료 조건](#5-에피소드-종료-조건)
6. [장애물 시스템](#6-장애물-시스템)
7. [물리 및 제어 시스템](#7-물리-및-제어-시스템)
8. [검증 시스템](#8-검증-시스템)

---

## 1. 시스템 개요

### 1.1 목표

- Isaac Sim 환경에서 모바일 로봇이 장애물을 피하면서 목표 지점에 도달하도록 학습
- **안정성 최우선**: 급격한 움직임이나 미끄러짐 없이 부드럽게 주행
- **동적 환경**: 움직이는 장애물을 회피하는 능력 학습

### 1.2 파일 구조

```
rl_navigation2/
├── configs/
│   └── config.yaml          # 통합 설정 파일
├── scripts/
│   ├── train.py             # 학습 스크립트
│   └── test_goal_arrival.py # 목표 도달 테스트
├── src/
│   ├── env/
│   │   └── isaac_env.py     # Isaac Sim 환경 (물리, 장애물)
│   └── ...
```

---

## 2. 환경 구성 (IsaacEnv)

### 2.1 물리 설정 (_setup_physics)

Sim-to-Real 전이를 위해 현실적인 물리 설정을 적용했습니다.

```python
def _setup_physics(self):
    # 1. 타임스텝 동기화 (Physics scenes stepping error 해결)
    physx_scene.CreateTimeStepsPerSecondAttr(int(1.0 / self._physics_dt))
    
    # 2. 물리 정확도 향상
    physx_scene.CreateEnableCCDAttr(True)          # 연속 충돌 감지
    physx_scene.CreateEnableStabilizationAttr(True) # 물리 안정화
    
    # 3. 마찰력 재질 (Config에서 설정 가능)
    # 로봇용 고마찰 재질 (미끄러짐 방지)
    robot_friction = config.get("robot_friction", 1.5)
    # 장애물용 저마찰 재질 (잘 밀리도록)
    obstacle_friction = config.get("obstacle_friction", 0.1)
```

### 2.2 로봇 제어 (step 함수)

안정적인 주행을 위해 속도 제어 로직을 개선했습니다.

```python
def step(self, action):
    # 1. 후진 금지 (Min Speed = 0)
    linear_action = max(0.0, action[0])
    
    # 2. 속도 스무딩 (급격한 가속 방지)
    smoothing = 0.95
    current_vel = smoothing * prev_vel + (1 - smoothing) * target_vel
    
    # 3. 속도 제한 (Config 설정)
    # max_linear_vel: 0.05 m/s (매우 느리게 설정하여 안정성 확보)
    # max_angular_vel: 0.3 rad/s
```

---

## 6. 장애물 시스템

### 6.1 동적 장애물 (Dynamic Obstacles)

- **형태**: 안정적인 원기둥 (반지름 0.15m, 높이 0.4m)
  - 기존의 높은 원기둥(0.8m)은 잘 넘어지는 문제가 있어 높이를 낮춤
- **이동**: 속도 기반 이동 (`set_linear_velocity`)
  - 위치 강제 변경(`set_world_pose`) 대신 물리 엔진의 속도를 제어하여 자연스러운 상호작용 유도
- **속도**: 0.1 m/s (Config에서 `dynamic_speed`로 조절 가능)
- **마찰**: 저마찰 재질 적용 (잘 미끄러짐)

### 6.2 충돌 회피 로직

```python
def _update_dynamic_obstacles(self):
    # 1. 경계 벽 충돌 시 반사
    if hit_wall: velocity *= -1
    
    # 2. 정적 장애물 회피
    if near_static_obstacle:
        direction = bounce_direction
        velocity = direction * speed
    
    # 3. 넘어짐 방지
    set_angular_velocity(0) # 회전 속도를 0으로 유지
```

---

## 8. 검증 시스템

### 8.1 목표 도달 테스트 (`test_goal_arrival.py`)

강화학습 없이 로봇의 기구학적/물리적 설정이 올바른지 확인하는 스크립트입니다.

- **제어기**: 비례 제어 (Proportional Controller)
- **동작**:
  1. 목표 방향과 현재 방향의 오차 계산
  2. 오차에 비례하여 회전 (`Kp_angular = 3.0`)
  3. 방향이 맞으면 전진 (`Kp_linear = 0.8`)
- **목적**: 학습 문제인지, 환경 설정 문제인지 구분하기 위함

---

*문서 최종 업데이트: 2026-01-14*
