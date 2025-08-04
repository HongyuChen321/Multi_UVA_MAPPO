import numpy as np
import gymnasium as gym
from gymnasium import spaces
from model_manager import ModelManager
from config import *
import pandas as pd

class MAPPOHerdingEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.num_boids = 6
        self.num_herders = 2
        self.shape = env_shape
        self.start_center = (self.shape[0] * 0.2, self.shape[1] * 0.5)
        self.target_center = (self.shape[0] * 0.8, self.shape[1] * 0.5)
        self.observation_dim = 10
        self.action_dim = 2

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.observation_dim,),
            dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-acceleration_max, high=acceleration_max,
            shape=(self.action_dim,),
            dtype=np.float32
        )
        self.model_manager = None

        # 奖励
        self.reward_complete_history = []
        self.reward_closer_history = []
        self.reward_out_history = []
        self.reward_push_history = []
        self.reward_away_history = []
        self.reward_keep_history = []

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.model_manager = ModelManager(
            num_boids=self.num_boids,
            num_herders=self.num_herders,
            shape=self.shape,
            start_center=self.start_center,
            target_center=self.target_center
        )
        if seed is not None:
            np.random.seed(seed)
        obs = self._get_observations()
        global_state = self.get_global_state()
        return obs, global_state

    def step(self, actions):
        accelerations = np.clip(np.array(actions), -acceleration_max, acceleration_max)
        self.model_manager.update_all_herders_velocities(accelerations)
        self.model_manager.update_all_herders_positions()
        self.model_manager.update_all_boids_velocities()
        self.model_manager.update_all_boids_positions()
        self.model_manager.update_centers()
        obs = self._get_observations()
        global_state = self.get_global_state()
        rewards = [self._compute_rewards()] * self.num_herders
        terminated = self._check_terminated()
        truncated = self._check_truncated()
        dones = [terminated or truncated] * self.num_herders
        info = {}
        return obs, global_state, rewards, dones, info

    def _get_observations(self):
        observations = []
        boids_center = self.model_manager.boids_center
        for i, herder in enumerate(self.model_manager.herders):
            obs = []
            herder_pos = np.array(herder.position_now)
            obs.extend(herder.position_now)  # 2
            obs.extend(herder.velocity_now)  # 2
            other_idx = 1 - i
            if other_idx < len(self.model_manager.herders):
                obs.extend(self.model_manager.herders[other_idx].position_now - herder_pos)  # 2
            else:
                obs.extend([0.0, 0.0])
            obs.extend(boids_center - herder_pos)  # 2
            obs.extend(np.array(self.target_center) - herder_pos)  # 2
            observations.append(np.array(obs, dtype=np.float32))
        return np.array(observations, dtype=np.float32)

    def get_global_state(self):
        boids_pos = np.concatenate([b.position_now for b in self.model_manager.boids])
        herders_pos = np.concatenate([h.position_now for h in self.model_manager.herders])
        target_pos = np.array(self.target_center, dtype=np.float32)
        return np.concatenate([boids_pos, herders_pos, target_pos], dtype=np.float32)

    def _compute_rewards(self):
        def gaussian(x: float, mu: float, sigma: float) -> float:
            return np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))
        
        def dir_x_to_y(x: np.array, y: np.array) -> np.array:
            """计算从x指向y的单位向量"""
            direction = y - x
            norm = np.linalg.norm(direction)
            return direction / norm if norm > 0 else np.zeros_like(direction)
        
        # 计算任务完成的奖励
        reward_complete = 0.0
        if self._check_terminated():
            reward_complete = 15

        # 计算boid接近目标点的奖励
        reward_closer = 0.0
        for boid in self.model_manager.boids:
            dis_now = np.linalg.norm(boid.position_now - np.array(self.target_center))
            dis_last = np.linalg.norm(boid.position_last - np.array(self.target_center))
            reward_1 = gaussian(dis_now, 0, 150)
            reward_2 = gaussian(dis_last, 0, 150)
            reward_closer += reward_1 - reward_2

        # 计算粒子出界的惩罚
        reward_out = 0.0
        for boid in self.model_manager.boids:
            if not (0 <= boid.position_now[0] <= self.shape[0] and 0 <= boid.position_now[1] <= self.shape[1]):
                reward_out = -1.0
                break
        for herder in self.model_manager.herders:
            if not (0 <= herder.position_now[0] <= self.shape[0] and 0 <= herder.position_now[1] <= self.shape[1]):
                reward_out = -1.0
                break

        # 计算herder远离boid的惩罚
        reward_away = 0.0
        herders_center = np.array(self.model_manager.herders_center)
        boids_center = np.array(self.model_manager.boids_center)
        dis_herders_boids = np.linalg.norm(herders_center - boids_center)
        if 20 < dis_herders_boids < 30:
            reward_away += 0.1
        else:
            reward_away -= 0.1
        
        # 计算herder推动boid的奖励
        reward_push = 0.0
        if np.dot(boids_center - herders_center, np.array(self.target_center) - herders_center) > 0:
            reward_push += 0.1
        else:
            reward_push -= 0.1
        
        # 计算herders不能距离太近的惩罚
        reward_keep = 0.0
        distance_herders = np.linalg.norm(self.model_manager.herders[0].position_now - self.model_manager.herders[1].position_now)
        if 15 < distance_herders < 25:
            reward_keep += 0.1
        else:
            reward_keep -= 0.1
        
        # 记录奖励
        self.reward_complete_history.append(reward_complete)
        self.reward_closer_history.append(reward_closer)
        self.reward_out_history.append(reward_out)
        self.reward_push_history.append(reward_push)
        self.reward_away_history.append(reward_away)
        self.reward_keep_history.append(reward_keep)

        # 返回所有奖励
        return reward_complete + reward_closer + reward_out + reward_push + reward_away + reward_keep

    def _check_terminated(self):
        target_pos = np.array(self.target_center)
        boids_in_target = sum(1 for boid in self.model_manager.boids
                              if np.linalg.norm(boid.position_now - target_pos) <= radius_target)
        return boids_in_target == self.num_boids

    def _check_truncated(self):
        # 检查是否有boid出界
        for boid in self.model_manager.boids:
            if not (0 <= boid.position_now[0] <= self.shape[0] and 0 <= boid.position_now[1] <= self.shape[1]):
                return True
        # 检查是否有herder出界
        for herder in self.model_manager.herders:
            if not (0 <= herder.position_now[0] <= self.shape[0] and 0 <= herder.position_now[1] <= self.shape[1]):
                return True
        return False

    def save_step_rewards_to_excel(self, filename="step_rewards.xlsx"):
        data = {
            "reward_complete": self.reward_complete_history,
            "reward_closer": self.reward_closer_history,
            "reward_out": self.reward_out_history,
            "reward_push": self.reward_push_history,
            "reward_away": self.reward_away_history,
            "reward_keep": self.reward_keep_history,
        }
        df = pd.DataFrame(data)
        df.to_excel(filename, index=False)  # 每列是奖励类型，每行为每一步

    def get_observation_space_size(self):
        return self.observation_dim

    def get_action_space_size(self):
        return self.action_dim

    def get_num_agents(self):
        return self.num_herders

def create_herding_env():
    return MAPPOHerdingEnv()