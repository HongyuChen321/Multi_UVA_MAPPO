from config import *
import numpy as np


class Particle:
    """通用粒子模型，包含位置、速度和最大速度"""
    def __init__(self, x: float, y: float, vx: float = 0.0, vy: float = 0.0, max_speed: float = 1.0):
        self.position_now = np.array([x, y], dtype=float)
        self.position_last = np.array([x, y], dtype=float)
        self.velocity_now = np.array([vx, vy], dtype=float)
        self.velocity_last = np.array([vx, vy], dtype=float)
        self.max_speed = max_speed


class ModelManager:
    def __init__(self, num_boids: int, num_herders: int,
                 shape: tuple[float, float] = None,
                 start_center: tuple[float, float] = None, target_center: tuple[float, float] = None):
        # 环境等参数配置
        self.length, self.width = shape
        self.start_center = start_center
        self.target_center = target_center

        self.num_boids = num_boids
        self.num_herders = num_herders
        self.boids: list[Particle] = []
        self.herders: list[Particle] = []
        self.boids_center = np.array([0.0, 0.0])
        self.herders_center = np.array([0.0, 0.0])

        # 初始化boids和herders
        self._initialize_boids()
        self._initialize_herders()
        self.update_centers()

    def _initialize_herders(self):
        """初始化herders"""
        self.herders.clear()
        center = self.start_center if self.start_center is not None else (self.length / 2, self.width / 2)
        for _ in range(self.num_herders):
            theta = np.random.uniform(3 * np.pi /4, 5 * np.pi / 4)
            r = np.random.uniform(radius_start * 0.9, radius_start)
            x = center[0] + r * np.cos(theta)
            y = center[1] + r * np.sin(theta)
            self.herders.append(Particle(x, y, 0, 0, v_herder_max))

    def _initialize_boids(self):
        """初始化boids"""
        self.boids.clear()
        center = self.start_center if self.start_center is not None else (self.length / 2, self.width / 2)
        for _ in range(self.num_boids):
            theta = np.random.uniform(0, 2 * np.pi)
            r = np.random.uniform(0, radius_start * 0.4)  # 更紧密的初始分布
            x = center[0] + r * np.cos(theta)
            y = center[1] + r * np.sin(theta)
            self.boids.append(Particle(x, y, 0, 0, v_boid_max))

    def _calculate_distance(self, obj1, obj2) -> float:
        """计算两个对象之间的距离"""
        p1 = obj1.position_now if hasattr(obj1, 'position_now') else np.array(obj1)
        p2 = obj2.position_now if hasattr(obj2, 'position_now') else np.array(obj2)
        return np.linalg.norm(p1 - p2)

    def _separation(self, boid: Particle) -> np.ndarray:
        """分离规则：在2D空间计算，避免过度拥挤"""
        steer = np.zeros(2)
        count = 0

        for other in self.boids:
            d = self._calculate_distance(boid, other)
            if 0 < d <= distance_separation:
                steer += (boid.position_now - other.position_now) / d**3
                count += 1

        return steer / count if count else steer

    def _alignment(self) -> np.ndarray:
        """对齐规则：在2D空间计算速度对齐"""
        if not self.boids: return np.zeros(2)
        return sum(b.velocity_now for b in self.boids) / len(self.boids)

    def _cohesion(self, boid: Particle) -> np.ndarray:
        """聚合规则：在2D空间计算向质心的移动"""
        if not self.boids: return np.zeros(2)
        center = sum(b.position_now for b in self.boids) / len(self.boids)
        return center - boid.position_now  # 向质心移动的向量

    def _update_herder_velocity(self, herder: Particle, acceleration: np.ndarray):
        """更新单个herder的速度"""
        herder.velocity_last = herder.velocity_now.copy()
        herder.velocity_now += acceleration
        norm = np.linalg.norm(herder.velocity_now)
        if norm > herder.max_speed:
            herder.velocity_now = herder.velocity_now / norm * herder.max_speed

    def _update_herder_position(self, herder: Particle):
        """更新单个herder的位置"""
        herder.position_last = herder.position_now.copy()
        herder.position_now += herder.velocity_now

    def _update_boid_velocity(self, boid: Particle):
        """更新单个boid的速度"""
        # 计算boid内部速度
        sep = self._separation(boid) * a_separation
        ali = self._alignment() * a_alignment
        coh = self._cohesion(boid) * a_cohesion
        v_boid = sep + ali + coh

        # 计算boid与herder交互速度
        v_h2b = np.zeros(2)
        for herder in self.herders:
            d = self._calculate_distance(boid, herder)
            if d != 0:  # 避免除零
                v_h2b += (boid.position_now - herder.position_now) / d**3

        # 更新实际速度
        boid.velocity_last = boid.velocity_now.copy()
        boid.velocity_now = a_v_boid * v_boid + a_v_h2b * v_h2b
        norm = np.linalg.norm(boid.velocity_now)
        if norm > boid.max_speed:
            boid.velocity_now = boid.velocity_now / norm * boid.max_speed

    def _update_boid_position(self, boid: Particle):
        """更新单个boid的位置"""
        boid.position_last = boid.position_now.copy()
        boid.position_now += boid.velocity_now

    def update_all_boids_velocities(self):
        """更新所有boids的速度"""
        for boid in self.boids:
            self._update_boid_velocity(boid)

    def update_all_boids_positions(self):
        """更新所有boids的位置"""
        for boid in self.boids:
            self._update_boid_position(boid)

    def update_all_herders_velocities(self, accelerations: np.ndarray):
        """更新所有herders的速度"""
        for i, herder in enumerate(self.herders):
            self._update_herder_velocity(herder, accelerations[i])

    def update_all_herders_positions(self):
        """更新所有herders的位置"""
        for herder in self.herders:
            self._update_herder_position(herder)

    def update_centers(self):
        """更新boids和herders的质心位置"""
        self.boids_center = np.mean([b.position_now for b in self.boids], axis=0)
        self.herders_center = np.mean([h.position_now for h in self.herders], axis=0)
