import gymnasium as gym
import numpy as np
from typing import Dict, Any, Tuple
import os
import math

# Isaac Sim 관련 라이브러리 임포트
# 주의: SimulationApp은 다른 omni 모듈보다 가장 먼저 실행되어야 함
import isaacsim # Isaac Sim 4.0+ 권장 사항
from omni.isaac.kit import SimulationApp

class IsaacEnv(gym.Env):
    """
    Isaac Sim 환경을 위한 래퍼 클래스입니다.
    USD 로봇 모델을 로드하고, 장애물을 생성하며, 표준 Gymnasium API를 제공합니다.
    로봇은 differential drive 방식으로 제어됩니다.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, usd_path: str, config: Dict[str, Any] = None, headless: bool = True):
        super().__init__()
        
        # SimulationApp 초기화 (가장 먼저 수행)
        self.headless = headless
        self.simulation_app = SimulationApp({"headless": self.headless})
        
        # Isaac Sim 코어 모듈 임포트 (SimulationApp 실행 후 가능)
        from omni.isaac.core import World
        from omni.isaac.core.utils.stage import add_reference_to_stage, open_stage
        from omni.isaac.core.robots import Robot
        from omni.isaac.core.prims import RigidPrim
        from omni.isaac.core.articulations import Articulation
        from omni.isaac.core.articulations import Articulation
        import omni.physx as physx
        
        self.usd_path = usd_path
        self.config = config or {}
        
        # Physics DT 설정 (Reference: 1/500)
        self._physics_dt = 1.0 / 500.0
        self._rendering_dt = 1.0 / 60.0
        
        # LiDAR 설정
        self.lidar_config = self.config.get("lidar", {})
        self.num_rays = self.lidar_config.get("num_rays", 36)
        self.max_range = self.lidar_config.get("max_range", 3.0)
        self.min_range = self.lidar_config.get("min_range", 0.1)
        
        # 레이 방향 벡터 미리 계산 (로봇 로컬 좌표계)
        # 전방 180도 (-90도 ~ +90도)
        # X축이 전방(0도)이라고 가정
        angles = np.linspace(-np.pi/2, np.pi/2, self.num_rays)
        self._lidar_rays = np.zeros((self.num_rays, 3))
        self._lidar_rays[:, 0] = np.cos(angles)
        self._lidar_rays[:, 1] = np.sin(angles)
        
        # 관측 공간 및 행동 공간 정의
        # 5 (정규화된 goal info) + num_rays (정규화된 LiDAR)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(5 + self.num_rays,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        
        # 속도 스케일링
        self.max_linear_vel = self.config.get("max_linear_vel", 0.5)  # m/s
        self.max_angular_vel = self.config.get("max_angular_vel", 1.0)  # rad/s
        
        # Arena 크기 (정규화용)
        arena = self.config.get("arena", {"x_min": -3.5, "x_max": 3.5, "y_min": -3.5, "y_max": 3.5})
        self._max_dist = np.sqrt((arena["x_max"] - arena["x_min"])**2 + (arena["y_max"] - arena["y_min"])**2)
        
        self._robot = None
        self._robot_base_link = None
        self._robot_initial_pos = None  # USD에서 가져온 초기 위치 저장
        self._robot_initial_ori = None  # USD에서 가져온 초기 방향 저장
        self._obstacles = []
        self._goal = np.array([2.0, 2.0])
        self._episode_step = 0
        self._max_steps = self.config.get("max_steps", 500)
        self._current_yaw = 0.0
        self._prev_dist = 10.0  # 초기값을 유한한 값으로 설정 (inf 방지)
        self._prev_action = np.array([0.0, 0.0])  # 이전 액션 저장 (부드러운 제어용)
        self._goal_marker = None  # 목표 지점 시각화 마커
        
        # USD 로드 (전체 씬 로드) - World 생성 전에 수행
        self._load_scene()
        
        # 시뮬레이션 월드 생성 (씬 로드 후)
        # USD에 이미 바닥이 있을 수 있으므로 ground plane 추가하지 않음
        # 시뮬레이션 월드 생성 (씬 로드 후)
        # USD에 이미 바닥이 있을 수 있으므로 ground plane 추가하지 않음
        # Reference settings: physics_dt=1/500, rendering_dt=1/60
        self._world = World(stage_units_in_meters=1.0, physics_dt=self._physics_dt, rendering_dt=self._rendering_dt)
        
        # 물리 설정 (sim-to-real 전이를 위한 현실적인 값)
        self._setup_physics()
        
        # 월드 초기화
        self._world.reset()
        
        # 로봇 초기화
        self._setup_robot()
        
        # 장애물 생성
        self._spawn_obstacles()
        
        # 목표 마커 생성
        self._create_goal_marker()
        
        # 다시 월드 리셋 (장애물 포함)
        self._world.reset()
        
        print("[IsaacEnv] 환경 초기화 완료")

    def _load_scene(self):
        """
        USD 씬을 로드합니다.
        """
        from omni.isaac.core.utils.stage import open_stage, add_reference_to_stage
        
        if os.path.exists(self.usd_path):
            print(f"[IsaacEnv] 씬 로드 중: {self.usd_path}")
            # USD 씬을 직접 열기
            open_stage(usd_path=self.usd_path)
        else:
            print(f"[경고] USD 파일을 찾을 수 없습니다: {self.usd_path}")
    
    def _setup_physics(self):
        """
        Sim-to-Real 전이를 위한 현실적인 물리 설정을 적용합니다.
        """
        try:
            from pxr import UsdPhysics, PhysxSchema, Gf
            import omni.usd
            
            stage = omni.usd.get_context().get_stage()
            
            # 물리 씬 설정
            physics_scene_path = "/physicsScene"
            physics_prim = stage.GetPrimAtPath(physics_scene_path)
            
            if not physics_prim.IsValid():
                # 물리 씬이 없으면 생성
                physics_scene = UsdPhysics.Scene.Define(stage, physics_scene_path)
                physics_prim = physics_scene.GetPrim()
            
            # PhysX 스키마 적용
            if physics_prim.IsValid():
                physx_scene = PhysxSchema.PhysxSceneAPI.Apply(physics_prim)
                
                # 타임스텝 설정 (Physics scenes stepping is not the same 에러 방지)
                physx_scene.CreateTimeStepsPerSecondAttr(int(1.0 / self._physics_dt))
                
                # 시뮬레이션 정확도 향상 (sim-to-real)
                physx_scene.CreateEnableCCDAttr(True)  # 연속 충돌 감지
                physx_scene.CreateEnableStabilizationAttr(True)  # 안정화
                physx_scene.CreateBounceThresholdAttr(0.2)  # 바운스 임계값
                
                # 중력 설정 (UsdPhysics.Scene 사용)
                physics_scene = UsdPhysics.Scene.Get(stage, physics_scene_path)
                if physics_scene:
                    physics_scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
                    physics_scene.CreateGravityMagnitudeAttr(9.81)
                    print(f"[IsaacEnv] 중력 설정: 방향=(0,0,-1), 크기=9.81")
                
                print(f"[IsaacEnv] 물리 설정 완료 (timesteps/s: {int(1.0/self._physics_dt)}, CCD 활성화)")
                
                # Config에서 마찰계수 가져오기
                physics_config = self.config.get("physics", {})
                robot_friction = physics_config.get("robot_friction", 1.5)
                obstacle_friction = physics_config.get("obstacle_friction", 0.1)
                
                # 마찰력 설정을 위한 물리 재질 생성
                material_path = "/World/Physics_Materials/HighFriction"
                if not stage.GetPrimAtPath(material_path).IsValid():
                    UsdPhysics.MaterialAPI.Define(stage, material_path)
                    material_prim = stage.GetPrimAtPath(material_path)
                    physx_material_api = PhysxSchema.PhysxMaterialAPI.Apply(material_prim)
                    physx_material_api.CreateStaticFrictionAttr(robot_friction)
                    physx_material_api.CreateDynamicFrictionAttr(robot_friction)
                    physx_material_api.CreateRestitutionAttr(0.0)
                    print(f"[IsaacEnv] 로봇용 고마찰 재질 생성 (friction={robot_friction})")
                
                # 낮은 마찰력 재질 (동적 장애물용)
                low_friction_path = "/World/Physics_Materials/LowFriction"
                if not stage.GetPrimAtPath(low_friction_path).IsValid():
                    UsdPhysics.MaterialAPI.Define(stage, low_friction_path)
                    material_prim = stage.GetPrimAtPath(low_friction_path)
                    physx_material_api = PhysxSchema.PhysxMaterialAPI.Apply(material_prim)
                    physx_material_api.CreateStaticFrictionAttr(obstacle_friction)
                    physx_material_api.CreateDynamicFrictionAttr(obstacle_friction)
                    physx_material_api.CreateRestitutionAttr(0.3)
                    print(f"[IsaacEnv] 장애물용 저마찰 재질 생성 (friction={obstacle_friction})")
                    
                    # 바닥(GroundPlane)에 재질 적용 시도
                    # USD 구조에 따라 다를 수 있음. 보통 /World/GroundPlane 또는 /World/defaultGroundPlane
                    ground_paths = ["/World/GroundPlane", "/World/defaultGroundPlane", "/World/groundPlane"]
                    for gp in ground_paths:
                        ground_prim = stage.GetPrimAtPath(gp)
                        if ground_prim.IsValid():
                            # 재질 바인딩
                            binding_api = UsdPhysics.CollisionAPI.Apply(ground_prim)
                            # API가 다를 수 있음. 간단히는 PhysicsMaterialBindingAPI 사용
                            # 하지만 여기서는 복잡성을 피하기 위해 로그만 남김.
                            # 사용자가 직접 USD에서 바닥 재질을 수정하거나, 
                            # 로봇 휠의 재질을 수정하는 것이 좋음.
                            pass
        except Exception as e:
            print(f"[경고] 물리 설정 중 오류 (기본값 사용): {e}")
    
    def _create_goal_marker(self):
        """
        목표 지점을 시각적으로 표시하는 마커를 생성합니다.
        """
        from omni.isaac.core.objects import VisualCylinder, VisualCuboid
        
        try:
            # 녹색 원기둥으로 목표 표시 (물리 충돌 없음)
            self._goal_marker = VisualCylinder(
                prim_path="/World/GoalMarker",
                name="goal_marker",
                position=np.array([self._goal[0], self._goal[1], 0.01]),
                radius=0.3,
                height=0.02,
                color=np.array([0.0, 1.0, 0.0])  # 녹색
            )
            self._world.scene.add(self._goal_marker)
            print(f"[IsaacEnv] 목표 마커 생성: {self._goal}")
        except Exception as e:
            print(f"[경고] 목표 마커 생성 실패: {e}")
    
    def _update_goal_marker(self):
        """
        목표 마커 위치를 업데이트합니다.
        """
        if self._goal_marker is not None:
            try:
                self._goal_marker.set_world_pose(
                    position=np.array([self._goal[0], self._goal[1], 0.01])
                )
            except Exception:
                pass
    
    def _create_boundary_walls(self, arena):
        """
        Arena 경계에 벽을 생성합니다.
        """
        from omni.isaac.core.objects import FixedCuboid
        
        wall_height = 1.0
        wall_thickness = 0.1
        
        x_size = arena["x_max"] - arena["x_min"]
        y_size = arena["y_max"] - arena["y_min"]
        center_x = (arena["x_max"] + arena["x_min"]) / 2
        center_y = (arena["y_max"] + arena["y_min"]) / 2
        
        walls = [
            # 이름, 위치 (x, y, z), 크기 (x, y, z)
            ("wall_north", [center_x, arena["y_max"], wall_height/2], [x_size, wall_thickness, wall_height]),
            ("wall_south", [center_x, arena["y_min"], wall_height/2], [x_size, wall_thickness, wall_height]),
            ("wall_east", [arena["x_max"], center_y, wall_height/2], [wall_thickness, y_size, wall_height]),
            ("wall_west", [arena["x_min"], center_y, wall_height/2], [wall_thickness, y_size, wall_height]),
        ]
        
        self._walls = []
        for name, pos, size in walls:
            try:
                wall = FixedCuboid(
                    prim_path=f"/World/Walls/{name}",
                    name=name,
                    position=np.array(pos),
                    scale=np.array(size),
                    color=np.array([0.3, 0.3, 0.3])  # 회색
                )
                self._world.scene.add(wall)
                self._walls.append(wall)
            except Exception as e:
                print(f"[경고] 벽 {name} 생성 실패: {e}")
        
        print(f"[IsaacEnv] 경계 벽 {len(self._walls)}개 생성 완료")
    
    def _update_dynamic_obstacles(self):
        """
        동적 장애물을 이동시킵니다. 정적 장애물과의 충돌을 피합니다.
        """
        if not hasattr(self, '_dynamic_obstacles') or not self._dynamic_obstacles:
            return
        
        arena = self.config.get("arena", {"x_min": -2.5, "x_max": 2.5, "y_min": -2.5, "y_max": 2.5})
        static_positions = getattr(self, '_static_positions', [])
        
        for i, (obstacle, vel) in enumerate(zip(self._dynamic_obstacles, self._dynamic_velocities)):
            try:
                # 속도 기반 이동으로 변경 (Physics와 자연스럽게 상호작용)
                # 현재 위치 확인
                pos, _ = obstacle.get_world_pose()
                
                # 디버깅: 속도와 위치 출력 (첫 번째 장애물만)
                if i == 0 and self._episode_step % 100 == 0:
                    print(f"[DynamicObstacle {i}] Pos: {pos}, Vel: {self._dynamic_velocities[i]}")
                
                # 경계 확인 및 속도 반전
                if pos[0] <= arena["x_min"] + 0.3 or pos[0] >= arena["x_max"] - 0.3:
                    self._dynamic_velocities[i][0] *= -1
                if pos[1] <= arena["y_min"] + 0.3 or pos[1] >= arena["y_max"] - 0.3:
                    self._dynamic_velocities[i][1] *= -1
                
                # 정적 장애물 회피
                for static_pos in static_positions:
                    dist = np.sqrt((pos[0] - static_pos[0])**2 + (pos[1] - static_pos[1])**2)
                    if dist < 0.6:  # 여유 있게 회피
                        # 반대 방향으로 튕겨나감
                        direction = np.array([pos[0] - static_pos[0], pos[1] - static_pos[1]])
                        norm = np.linalg.norm(direction)
                        if norm > 0:
                            direction /= norm
                        
                        # 현재 속도 크기 유지하되 방향 변경
                        speed = np.linalg.norm(self._dynamic_velocities[i])
                        self._dynamic_velocities[i] = direction * speed
                
                # 속도 적용
                # DynamicCylinder는 RigidPrim을 상속받으므로 set_linear_velocity 사용 가능
                if hasattr(obstacle, 'set_linear_velocity'):
                    # Z축 속도는 0으로 유지 (뜨지 않게)
                    vel = np.array([self._dynamic_velocities[i][0], self._dynamic_velocities[i][1], 0.0])
                    obstacle.set_linear_velocity(vel)
                    # 회전 방지 (넘어짐 방지)
                    if hasattr(obstacle, 'set_angular_velocity'):
                        obstacle.set_angular_velocity(np.array([0.0, 0.0, 0.0]))
                else:
                    # fallback: set_world_pose (이전 방식)
                    new_x = pos[0] + self._dynamic_velocities[i][0]
                    new_y = pos[1] + self._dynamic_velocities[i][1]
                    obstacle.set_world_pose(position=np.array([new_x, new_y, pos[2]]))
            except Exception:
                pass
    
    def _setup_robot(self):
        """
        로봇을 찾아서 설정합니다.
        """
        from omni.isaac.core.articulations import Articulation
        from omni.isaac.core.prims import RigidPrim
        from pxr import UsdPhysics, Usd
        import omni.usd
        
        stage = omni.usd.get_context().get_stage()
        
        # USD에서 로봇 찾기 (일반적인 경로들 시도)
        robot_paths = [
            "/World/Robot",
            "/Robot", 
            "/World/mobile_manipulator",
            "/mobile_manipulator",
            "/World/Robot/mobile_manipulator"
        ]
        
        robot_prim_path = None
        for path in robot_paths:
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                robot_prim_path = path
                print(f"[IsaacEnv] 로봇 발견: {path}")
                break
        
        if robot_prim_path is None:
            # 모든 prim 검색하여 ArticulationRoot 찾기
            print("[IsaacEnv] 기본 경로에서 로봇을 찾지 못함. 검색 중...")
            for prim in stage.Traverse():
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                    robot_prim_path = str(prim.GetPath())
                    print(f"[IsaacEnv] ArticulationRoot 발견: {robot_prim_path}")
                    break
        
        if robot_prim_path:
            self._robot = Articulation(prim_path=robot_prim_path, name="robot")
            self._world.scene.add(self._robot)
            
            # 관절에 댐핑 적용 (Articulation의 경우 Joint Drive 사용)
            try:
                from pxr import PhysxSchema, UsdPhysics
                robot_prim = stage.GetPrimAtPath(robot_prim_path)
                
                for prim in Usd.PrimRange(robot_prim):
                    # 휠 관절에 댐핑 적용
                    if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.Joint):
                        # DriveAPI를 사용하여 관절 드라이브 설정
                        drive_api = UsdPhysics.DriveAPI.Apply(prim, "angular")
                        drive_api.CreateDampingAttr(20.0)  # 관절 댐핑 (적당한 값)
                        drive_api.CreateStiffnessAttr(0.0)  # 스프링 강성 (속도 제어용이므로 0)
                        print(f"[IsaacEnv] 관절 댐핑 적용: {prim.GetPath()} (Damping=20.0)")
                    
                    # RigidBody에도 PhysX 댐핑 적용 시도
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        try:
                            physx_rb_api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                            physx_rb_api.CreateLinearDampingAttr(10.0)  # 낮춤
                            physx_rb_api.CreateAngularDampingAttr(10.0)  # 낮춤
                        except:
                            pass  # API가 없으면 무시
            except Exception as e:
                print(f"[경고] 댐핑 적용 실패: {e}")
            
            # 휠에 마찰력 재질 적용
            try:
                material_path = "/World/Physics_Materials/HighFriction"
                material_prim = stage.GetPrimAtPath(material_path)
                if material_prim.IsValid():
                    # 로봇 하위 prim 순회하며 휠 찾기
                    robot_prim = stage.GetPrimAtPath(robot_prim_path)
                    for prim in Usd.PrimRange(robot_prim):
                        name = prim.GetName()
                        if "wheel" in name.lower():
                            # CollisionAPI 적용 및 재질 바인딩
                            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                                UsdPhysics.CollisionAPI.Apply(prim)
                            
                            # 재질 바인딩
                            from pxr import UsdShade
                            UsdShade.MaterialBindingAPI(prim).Bind(
                                UsdShade.Material(material_prim),
                                UsdShade.Tokens.weakerThanDescendants,
                                "physics"
                            )
                            print(f"[IsaacEnv] 휠에 고마찰 재질 적용: {prim.GetPath()}")
            except Exception as e:
                print(f"[경고] 휠 마찰력 적용 실패: {e}")
            
            # 로봇의 초기 위치/방향 저장 (USD 원본 유지)
            # World.reset() 후에 호출해야 하므로 여기서는 None으로 유지
            
            # 로봇의 base_link 찾기 (위치 제어용)
            base_paths = [
                f"{robot_prim_path}/base_link",
                f"{robot_prim_path}/base_footprint",
                f"{robot_prim_path}/chassis",
                robot_prim_path
            ]
            for bp in base_paths:
                prim = stage.GetPrimAtPath(bp)
                if prim.IsValid():
                    self._robot_base_path = bp
                    break
            
            print(f"[IsaacEnv] 로봇 설정 완료: {robot_prim_path}")
        else:
            print("[경고] 로봇을 찾을 수 없습니다. 테스트용 큐브 생성")
            from omni.isaac.core.objects import DynamicCuboid
            self._robot = DynamicCuboid(
                prim_path="/World/TestRobot",
                name="robot",
                position=np.array([0, 0, 0.5]),
                scale=np.array([0.5, 0.5, 0.2]),
                color=np.array([0.0, 0.0, 1.0]),
                mass=10.0
            )
            self._world.scene.add(self._robot)
    
    def _spawn_obstacles(self):
        """
        설정에 따라 장애물(원기둥)을 생성합니다.
        """
        from omni.isaac.core.objects import DynamicCylinder, VisualCylinder, FixedCuboid
        
        obstacles_config = self.config.get("obstacles", {})
        static_count = obstacles_config.get("static_count", 5)
        dynamic_count = obstacles_config.get("dynamic_count", 3)
        
        arena = self.config.get("arena", {"x_min": -2.5, "x_max": 2.5, "y_min": -2.5, "y_max": 2.5})
        
        # 경계 벽 생성
        self._create_boundary_walls(arena)
        
        # 정적 장애물 위치 저장 (동적 장애물이 피하도록)
        self._static_positions = []
        
        total_count = static_count + dynamic_count
        print(f"[IsaacEnv] 장애물 {total_count}개 생성 중 (정적: {static_count}, 동적: {dynamic_count})...")
        
        self._dynamic_obstacles = []
        self._dynamic_velocities = []
        
        for i in range(total_count):
            # 로봇 시작 위치(원점) 근처는 피함
            while True:
                x = np.random.uniform(arena["x_min"] + 0.5, arena["x_max"] - 0.5)
                y = np.random.uniform(arena["y_min"] + 0.5, arena["y_max"] - 0.5)
                if np.sqrt(x**2 + y**2) > 0.8:
                    break
            
            name = f"obstacle_{i}"
            is_dynamic = i >= static_count
            
            try:
                if is_dynamic:
                    # 동적 장애물 (정적과 같은 크기의 원기둥, 낮은 높이로 안정적)
                    obstacle = DynamicCylinder(
                        prim_path=f"/World/Obstacles/{name}",
                        name=name,
                        position=np.array([x, y, 0.2]),  # 낮은 위치
                        radius=0.15,  # 정적 장애물과 같은 반지름
                        height=0.4,   # 낮은 높이 (안정적)
                        color=np.array([1.0, 0.5, 0.0]),  # 주황색
                        mass=0.3  # 가벼운 질량
                    )
                    self._world.scene.add(obstacle)
                    self._obstacles.append(obstacle)
                    self._dynamic_obstacles.append(obstacle)
                    
                    # Config에서 동적 장애물 속도 가져오기
                    dynamic_speed = self.config.get("obstacles", {}).get("dynamic_speed", 0.1)
                    
                    # 랜덤 방향으로 속도 설정
                    angle = np.random.uniform(0, 2 * np.pi)
                    vel = np.array([
                        dynamic_speed * np.cos(angle),
                        dynamic_speed * np.sin(angle)
                    ])
                    self._dynamic_velocities.append(vel)
                    print(f"[IsaacEnv] 동적 장애물 생성: {name}, 속도: {dynamic_speed:.2f}m/s")
                    
                else:
                    # 정적 장애물 (매우 무거움)
                    obstacle = DynamicCylinder(
                        prim_path=f"/World/Obstacles/{name}",
                        name=name,
                        position=np.array([x, y, 0.4]),
                        radius=0.15,
                        height=0.8,
                        color=np.array([1.0, 0.0, 0.0]),  # 빨간색
                        mass=1000.0  # 매우 무거워서 움직이지 않음
                    )
                    self._world.scene.add(obstacle)
                    self._obstacles.append(obstacle)
                    self._static_positions.append(np.array([x, y]))
                    
            except Exception as e:
                print(f"[경고] 장애물 {name} 생성 실패: {e}")
        
        print(f"[IsaacEnv] 장애물 {len(self._obstacles)}개 생성 완료 (동적: {len(self._dynamic_obstacles)}개)")

    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._world.reset()
        self._episode_step = 0
        
        # 목표 지점 샘플링
        self._sample_goal()
        
        # 목표 마커 위치 업데이트
        self._update_goal_marker()
        
        # 초기 위치 저장 (첫 리셋 시)
        if self._robot_initial_pos is None:
            pos, ori = self._robot.get_world_pose()
            self._robot_initial_pos = np.array(pos)
            self._robot_initial_ori = np.array(ori)
            print(f"[IsaacEnv] 로봇 초기 위치 저장: {self._robot_initial_pos}")
        
        # 로봇 위치/속도 초기화 (저장된 초기 위치 사용)
        self._reset_robot()
        
        self._current_yaw = 0.0
        self._prev_dist = float('inf')
        self._prev_action = np.array([0.0, 0.0])  # 이전 액션 초기화
        
        # 물리 안정화를 위해 몇 스텝 진행
        for _ in range(10):
            self._world.step(render=not self.headless)
        
        obs = self._get_observation()
        print(f"[IsaacEnv] 에피소드 시작 - 목표: [{self._goal[0]:.2f}, {self._goal[1]:.2f}]")
        
        # Info 반환 (Gym API 준수 및 초기 시각화 데이터 제공)
        info = {
            "goal": self._goal.tolist(),
            "robot_pos": self._get_robot_position().tolist(),
            "robot_yaw": self._current_yaw
        }
        return obs, info
    
    def _reset_robot(self):
        """
        로봇을 초기 위치로 리셋합니다.
        """
        # Articulation인 경우 관절 속도만 초기화 (위치는 USD 원본 유지)
        if hasattr(self._robot, 'set_joint_velocities'):
            num_dof = self._robot.num_dof
            if num_dof > 0:
                self._robot.set_joint_velocities(np.zeros(num_dof))
        
        # USD 원본 자세로 리셋
        if self._robot_initial_pos is not None and self._robot_initial_ori is not None:
            if hasattr(self._robot, 'set_world_pose'):
                self._robot.set_world_pose(
                    position=self._robot_initial_pos, 
                    orientation=self._robot_initial_ori
                )
        
        # 속도 초기화
        if hasattr(self._robot, 'set_linear_velocity'):
            self._robot.set_linear_velocity(np.array([0.0, 0.0, 0.0]))
        if hasattr(self._robot, 'set_angular_velocity'):
            self._robot.set_angular_velocity(np.array([0.0, 0.0, 0.0]))

    def _sample_goal(self):
        """
        허용된 영역 내에서 새로운 목표 지점을 샘플링합니다.
        장애물과의 충돌을 방지합니다.
        """
        arena = self.config.get("arena", {"x_min": -5, "x_max": 5, "y_min": -5, "y_max": 5})
        
        # 장애물 위치 가져오기 (정적 + 동적)
        obstacle_positions = []
        
        # 정적 장애물 위치
        if hasattr(self, '_static_positions'):
            obstacle_positions.extend(self._static_positions)
            
        # 동적 장애물 위치 (현재 위치 기준)
        if hasattr(self, '_dynamic_obstacles'):
            for obs in self._dynamic_obstacles:
                try:
                    pos, _ = obs.get_world_pose()
                    obstacle_positions.append(np.array(pos[:2]))
                except:
                    pass
        
        max_attempts = 100
        for _ in range(max_attempts):
            goal = np.array([
                np.random.uniform(arena["x_min"], arena["x_max"]),
                np.random.uniform(arena["y_min"], arena["y_max"]),
            ])
            
            # 1. 원점(로봇 시작점)에서 너무 가까우면 패스
            if np.linalg.norm(goal) < 1.0:
                continue
                
            # 2. 장애물과 너무 가까우면 패스
            valid = True
            for obs_pos in obstacle_positions:
                dist = np.linalg.norm(goal - obs_pos)
                # 장애물 반경(0.15) + 로봇 반경(0.25) + 여유(0.2) = 0.6
                if dist < 0.6:
                    valid = False
                    break
            
            if valid:
                self._goal = goal
                return
        
        # 실패 시 안전한 기본값 사용
        print("[IsaacEnv] 목표 샘플링 실패 (장애물 회피 불가), 기본값 사용")
        self._goal = np.array([2.0, 2.0])

    def step(self, action: np.ndarray):
        """
        행동을 적용하고 시뮬레이션을 한 단계 진행합니다.
        action: [선속도(v), 각속도(w)] - 정규화된 값 (-1 ~ 1)
        
        선속도: action[0] * max_linear_vel (음수면 0으로 클리핑 - 후진 금지)
        각속도: action[1] * max_angular_vel
        """
        # 선속도 계산 (후진 금지: 최소값 0)
        if len(action) >= 2:
            # action[0] (-1~1)을 0~1로 매핑하여 항상 전진 유도
            # 기존 max(0, action[0])은 50% 확률로 정지하여 회전만 하는 문제 발생
            linear_action = (float(action[0]) + 1.0) / 2.0
            linear_vel = linear_action * self.max_linear_vel
            angular_vel = float(action[1]) * self.max_angular_vel
        else:
            # 단일 액션인 경우 각속도만 제어, 선속도는 고정
            linear_vel = self.config.get("fixed_linear_vel", 0.05)
            angular_vel = float(action[0]) * self.max_angular_vel
        
        # 각속도 클리핑
        angular_vel = np.clip(angular_vel, -self.max_angular_vel, self.max_angular_vel)
        
        # 속도 스무딩 (안정적인 주행을 위해)
        smoothing = self.config.get("velocity_smoothing", 0.05)
        if smoothing > 0:
            linear_vel = smoothing * self._prev_action[0] + (1 - smoothing) * linear_vel
            angular_vel = smoothing * self._prev_action[1] + (1 - smoothing) * angular_vel
        
        # 이전 속도 저장
        self._prev_action = np.array([linear_vel, angular_vel])
        
        # 로봇에 속도 적용
        self._apply_velocity(linear_vel, angular_vel)
        
        # 동적 장애물 업데이트
        self._update_dynamic_obstacles()
        
        # 시뮬레이션 스텝
        # 참고: Headless 모드에서 PhysX Threading 경고가 발생할 수 있지만,
        # 이는 비동기 물리 처리 특성상 정상이며 시뮬레이션에 영향 없음
        self._world.step(render=True)
        
        self._episode_step += 1
        
        obs = self._get_observation()
        reward, done, info = self._compute_reward()
        
        # 디버그 출력
        if self._episode_step % 100 == 0:
            robot_pos = self._get_robot_position()
            print(f"[Step {self._episode_step}] 로봇: [{robot_pos[0]:.2f}, {robot_pos[1]:.2f}], "
                  f"목표: [{self._goal[0]:.2f}, {self._goal[1]:.2f}], 거리: {info['distance']:.2f}")
        
        return obs, reward, done, False, info
    
    def _apply_velocity(self, linear_vel: float, angular_vel: float):
        """
        로봇에 선속도와 각속도를 적용합니다.
        Articulation인 경우 휠 관절 속도로 변환합니다.
        """
        # 현재 로봇의 방향(yaw) 가져오기
        _, orientation = self._robot.get_world_pose()
        yaw = self._quat_to_yaw(orientation)
        self._current_yaw = yaw
        
        # Articulation인 경우 (휠 로봇)
        if hasattr(self._robot, 'get_dof_index'):
            # Differential drive 휠 속도 계산
            wheel_radius = self.config.get("wheel_radius", 0.05)
            wheel_base = self.config.get("wheel_base", 0.4)
            max_wheel_vel = self.config.get("max_wheel_velocity", 3.0)
            
            # 좌/우 휠 속도 계산
            left_vel = (linear_vel - angular_vel * wheel_base / 2) / wheel_radius
            right_vel = (linear_vel + angular_vel * wheel_base / 2) / wheel_radius
            
            # 휠 속도 클리핑
            left_vel = np.clip(left_vel, -max_wheel_vel, max_wheel_vel)
            right_vel = np.clip(right_vel, -max_wheel_vel, max_wheel_vel)
            
            # 휠 관절 이름으로 인덱스 찾기 (핵심 수정!)
            try:
                num_dof = self._robot.num_dof
                velocities = np.zeros(num_dof)
                
                # 휠 관절 이름 (USD에서 확인: fl_joint, fr_joint, rl_joint, rr_joint)
                # 전면 휠 사용
                left_idx = self._robot.get_dof_index("fl_joint")
                right_idx = self._robot.get_dof_index("fr_joint")
                
                if left_idx is not None and right_idx is not None:
                    velocities[left_idx] = left_vel
                    velocities[right_idx] = right_vel
                    
                    # 4륜 구동: 후면 휠에도 속도 적용
                    try:
                        rl_idx = self._robot.get_dof_index("rl_joint")
                        rr_idx = self._robot.get_dof_index("rr_joint")
                        if rl_idx is not None:
                            velocities[rl_idx] = left_vel
                        if rr_idx is not None:
                            velocities[rr_idx] = right_vel
                    except:
                        pass  # 후면 휠 없으면 무시
                    
                    self._robot.set_joint_velocities(velocities)
                else:
                    # 인덱스를 찾지 못한 경우 직접 속도 설정
                    print(f"[경고] 휠 관절 인덱스를 찾지 못함. 직접 속도 설정 사용.")
                    self._apply_direct_velocity(linear_vel, angular_vel, yaw)
            except Exception as e:
                # 관절 제어 실패 시 직접 속도 설정
                print(f"[경고] 관절 제어 실패: {e}")
                self._apply_direct_velocity(linear_vel, angular_vel, yaw)
        else:
            # RigidBody인 경우 직접 속도 설정
            self._apply_direct_velocity(linear_vel, angular_vel, yaw)
    
    def _apply_direct_velocity(self, linear_vel: float, angular_vel: float, yaw: float):
        """
        로봇에 직접 선속도와 각속도를 설정합니다.
        """
        vx = linear_vel * np.cos(yaw)
        vy = linear_vel * np.sin(yaw)
        
        if hasattr(self._robot, 'set_linear_velocity'):
            self._robot.set_linear_velocity(np.array([vx, vy, 0.0]))
        
        if hasattr(self._robot, 'set_angular_velocity'):
            self._robot.set_angular_velocity(np.array([0.0, 0.0, angular_vel]))
    
    def _quat_to_yaw(self, quat: np.ndarray) -> float:
        """
        쿼터니언을 yaw 각도로 변환합니다.
        """
        if len(quat) == 4:
            w, x, y, z = quat[0], quat[1], quat[2], quat[3]
            siny_cosp = 2.0 * (w * z + x * y)
            cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
            yaw = math.atan2(siny_cosp, cosy_cosp)
            return yaw
        return 0.0
    
    def _is_flipped(self) -> bool:
        """
        로봇이 뒤집혔는지 확인합니다 (roll 또는 pitch가 45도 이상).
        """
        _, orientation = self._robot.get_world_pose()
        w, x, y, z = orientation[0], orientation[1], orientation[2], orientation[3]
        
        # Roll (x축 회전)
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)
        
        # Pitch (y축 회전)
        sinp = 2.0 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = math.copysign(math.pi / 2, sinp)
        else:
            pitch = math.asin(sinp)
        
        # 45도(0.785 rad) 이상 기울어지면 뒤집힘으로 판단
        if abs(roll) > 0.785 or abs(pitch) > 0.785:
            print(f"[IsaacEnv] 로봇 뒤집힘 감지! Roll: {math.degrees(roll):.1f}°, Pitch: {math.degrees(pitch):.1f}°")
            return True
        return False

    def _get_observation(self) -> np.ndarray:
        """
        로봇의 상태 및 센서 데이터를 수집합니다.
        모든 값을 정규화하여 학습 효율을 높입니다.
        """
        position, orientation = self._robot.get_world_pose()
        robot_pos = np.array(position[:2])
        yaw = self._quat_to_yaw(orientation)
        
        # 속도 가져오기
        linear_vel = np.array([0.0, 0.0, 0.0])
        angular_vel = np.array([0.0, 0.0, 0.0])
        if hasattr(self._robot, 'get_linear_velocity'):
            linear_vel = self._robot.get_linear_velocity()
        if hasattr(self._robot, 'get_angular_velocity'):
            angular_vel = self._robot.get_angular_velocity()
        
        # 목표까지의 상대 위치
        goal_rel = self._goal - robot_pos
        goal_dist = np.linalg.norm(goal_rel)
        goal_angle = math.atan2(goal_rel[1], goal_rel[0]) - yaw
        goal_angle = math.atan2(math.sin(goal_angle), math.cos(goal_angle))  # -pi ~ pi 정규화
        
        # 장애물 최소 거리
        min_obs_dist = 10.0
        for obs in self._obstacles:
            if hasattr(obs, 'get_world_pose'):
                obs_pos, _ = obs.get_world_pose()
                obs_dist = np.linalg.norm(robot_pos - obs_pos[:2])
                min_obs_dist = min(min_obs_dist, obs_dist)
        
        # LiDAR 시뮬레이션
        lidar_ranges = self._simulate_lidar(position, orientation)
        self._latest_lidar = lidar_ranges  # 충돌 감지를 위해 저장
        
        # ===== 정규화된 상태 벡터 구성 =====
        # 핵심: 모든 값을 -1 ~ 1 또는 0 ~ 1 범위로 정규화
        obs = np.concatenate([
            np.array([
                # Goal 정보 (핵심 정보만 유지)
                goal_dist / self._max_dist,              # 정규화된 목표 거리 (0~1)
                np.cos(goal_angle),                      # 목표 방향 코사인 (전방=1, 후방=-1)
                np.sin(goal_angle),                      # 목표 방향 사인 (좌=1, 우=-1)
                # 속도 정보
                linear_vel[0] / self.max_linear_vel if self.max_linear_vel > 0 else 0.0,
                angular_vel[2] / self.max_angular_vel if self.max_angular_vel > 0 else 0.0,
            ], dtype=np.float32),
            lidar_ranges / self.max_range  # 정규화된 LiDAR (0~1)
        ])
        
        return obs
    
    def _simulate_lidar(self, robot_pos, robot_ori):
        """
        PhysX 레이캐스트를 사용하여 LiDAR를 시뮬레이션합니다.
        """
        import omni.physx as physx
        import carb
        from pxr import Gf, UsdGeom
        
        lidar_ranges = np.ones(self.num_rays, dtype=np.float32) * self.max_range
        
        # NaN 체크 - 위치가 유효하지 않으면 기본값 반환
        if (np.isnan(robot_pos[0]) or np.isnan(robot_pos[1]) or np.isnan(robot_pos[2]) or
            np.isnan(robot_ori[0]) or np.isnan(robot_ori[1]) or np.isnan(robot_ori[2]) or np.isnan(robot_ori[3])):
            return lidar_ranges
        
        # PhysX 씬 쿼리 인터페이스 가져오기
        physx_query_interface = physx.get_physx_scene_query_interface()
        
        # 로봇의 현재 회전 행렬 계산
        # robot_ori는 (w, x, y, z) 쿼터니언
        w, x, y, z = float(robot_ori[0]), float(robot_ori[1]), float(robot_ori[2]), float(robot_ori[3])
        rot = Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
        transform = Gf.Matrix4d(rot, Gf.Vec3d(float(robot_pos[0]), float(robot_pos[1]), float(robot_pos[2])))
        
        # 레이캐스트 시작점 (로봇 중심에서 약간 위)
        origin = np.array([robot_pos[0], robot_pos[1], 0.2])
        
        for i in range(self.num_rays):
            # 로컬 레이 방향을 월드 좌표계로 변환
            # 로컬 레이 방향을 월드 좌표계로 변환
            local_dir = self._lidar_rays[i]
            # 회전만 적용
            world_dir_gf = transform.TransformDir(Gf.Vec3d(local_dir[0], local_dir[1], local_dir[2]))
            world_dir = np.array([world_dir_gf[0], world_dir_gf[1], world_dir_gf[2]])
            
            # 2D 네비게이션을 위해 레이를 수평으로 강제 (바닥 충돌 방지)
            world_dir[2] = 0.0
            norm = np.linalg.norm(world_dir)
            if norm > 0:
                world_dir /= norm
            
            # 레이캐스트 시작점 조정 (로봇 본체 충돌 방지)
            # 로봇 반경보다 충분히 바깥에서 시작
            start_offset = 0.5
            start_pos = origin + world_dir * start_offset
            
            # 레이캐스트 수행
            # carb.Float3는 튜플로 전달 가능
            hit = physx_query_interface.raycast_closest(
                origin=carb.Float3(float(start_pos[0]), float(start_pos[1]), float(start_pos[2])),
                dir=carb.Float3(float(world_dir[0]), float(world_dir[1]), float(world_dir[2])),
                distance=self.max_range - start_offset
            )
            
            if hit["hit"]:
                # 자기 자신(로봇)과 충돌한 경우 무시
                if self._robot.prim_path in hit['collision']:
                    lidar_ranges[i] = self.max_range
                    continue

                dist = hit["distance"]
                if dist < self.min_range:
                    dist = self.min_range
                lidar_ranges[i] = dist
                
                # 디버깅: 충돌 임계값보다 가까운 물체가 무엇인지 확인
                # 스팸 방지를 위해 가장 가까운 레이 하나만 출력하거나, 
                # 충돌 시에만 출력하도록 _compute_reward에서 처리하는게 좋지만,
                # 여기서는 즉시 확인을 위해 출력
                if dist <= 0.2:
                     print(f"[LiDAR Debug] Ray {i} hit: {hit['collision']} (Robot: {self._robot.prim_path}) at dist {dist:.4f}")
                
        return lidar_ranges
    
    def _get_robot_position(self) -> np.ndarray:
        pos, _ = self._robot.get_world_pose()
        return np.array(pos[:2])

    def _compute_reward(self) -> Tuple[float, bool, dict]:
        """
        보상을 계산합니다.
        - 잠재력 기반 보상 (Potential-based Shaping)
        - 방향 보상 (Heading Reward)
        - 생존 페널티 (Time Penalty)
        """
        robot_pos = self._get_robot_position()
        _, orientation = self._robot.get_world_pose()
        yaw = self._quat_to_yaw(orientation)
        
        dist = np.linalg.norm(robot_pos - self._goal)
        arena = self.config.get("arena", {"x_min": -2.5, "x_max": 2.5, "y_min": -2.5, "y_max": 2.5})
        
        # 목표 방향 각도 계산
        goal_rel = self._goal - robot_pos
        goal_angle = math.atan2(goal_rel[1], goal_rel[0]) - yaw
        goal_angle = math.atan2(math.sin(goal_angle), math.cos(goal_angle))
        
        # ===== 보상 계산 =====
        reward = 0.0
        
        # NaN 체크 - 로봇 위치가 유효하지 않으면 큰 페널티 + 에피소드 종료
        if np.isnan(dist) or np.isnan(robot_pos[0]) or np.isnan(robot_pos[1]):
            print("[IsaacEnv] 경고: 로봇 위치가 NaN입니다. 에피소드를 리셋합니다.")
            info = {
                "distance": 0, 
                "collision": True,
                "collision_type": "nan_position",
                "goal_reached": False,
                "goal": self._goal.tolist(),
                "robot_pos": [0, 0],
                "robot_yaw": 0,
                "nearest_obstacle": [0, 0],
                "min_obstacle_dist": 0
            }
            return -100.0, True, info
        
        # 1. 거리 감소 보상 (Distance Reduction Reward) - 가장 중요
        # 이전 거리와 현재 거리의 차이에 비례하여 보상
        if self._prev_dist < 100.0:
            diff = self._prev_dist - dist
            # 전진하면 양수, 후진하면 음수
            reward += diff * 20.0  # 가중치 증가
        
        # 2. 생존 페널티 (Time Penalty) - 맴돌기 방지
        reward -= 0.1  # 너무 크면 움직이지 않을 수 있으므로 적당히 조절
        
        # 충돌 체크
        collision = False
        collision_type = None
        nearest_obstacle = np.array([100.0, 100.0])
        min_obs_dist = 100.0
        
        # 1. 장애물과 충돌 체크
        for obstacle in self._obstacles:
            if hasattr(obstacle, 'get_world_pose'):
                obs_pos, _ = obstacle.get_world_pose()
                obs_dist = np.linalg.norm(robot_pos - obs_pos[:2])
                if obs_dist < min_obs_dist:
                    min_obs_dist = obs_dist
                    nearest_obstacle = np.array(obs_pos[:2])
                
                if obs_dist < 0.45:
                    collision = True
                    collision_type = "obstacle_dist"
                    break
        
        # 2. LiDAR 기반 충돌 체크
        if hasattr(self, '_latest_lidar'):
            min_lidar = np.min(self._latest_lidar)
            collision_threshold = self.lidar_config.get("collision_threshold", 0.1)
            if min_lidar <= collision_threshold:
                collision = True
                collision_type = "lidar_collision"

        # 3. 벽과 충돌 체크
        wall_margin = 0.4
        if (robot_pos[0] <= arena["x_min"] + wall_margin or 
            robot_pos[0] >= arena["x_max"] - wall_margin or
            robot_pos[1] <= arena["y_min"] + wall_margin or 
            robot_pos[1] >= arena["y_max"] - wall_margin):
            collision = True
            collision_type = "wall"
        
        # Done 조건 결정
        done = False
        goal_reached = False
        
        if collision:
            reward = -100.0  # 충돌 시 큰 페널티 (고정값)
            done = True
            print(f"[IsaacEnv] 충돌! ({collision_type})")
        elif dist < 0.5:
            reward = 200.0  # 목표 도달 시 큰 보상 (고정값)
            done = True
            goal_reached = True
            print(f"[IsaacEnv] 목표 도달! 거리: {dist:.3f}")
        elif self._episode_step >= self._max_steps:
            done = True
            print(f"[IsaacEnv] 최대 스텝 도달 ({self._max_steps})")
        
        self._prev_dist = dist
        
        info = {
            "distance": dist, 
            "collision": collision,
            "collision_type": collision_type,
            "goal_reached": goal_reached,
            "goal": self._goal.tolist(),
            "robot_pos": robot_pos.tolist(),
            "robot_yaw": yaw,
            "nearest_obstacle": nearest_obstacle.tolist(),
            "min_obstacle_dist": min_obs_dist
        }
        return reward, done, info

    def render(self, mode="human"):
        return None

    def close(self):
        print("[IsaacEnv] 환경 종료 중...")
        self.simulation_app.close()
