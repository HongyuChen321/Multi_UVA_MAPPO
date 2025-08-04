import numpy as np
import torch
import os
from mappo_env import create_herding_env
from mappo_model import MultiAgentManager
from config import *

# PATH = "models/mappo_checkpoint_ep2000.pth"  # 你可以在这里指定模型路径
PATH = None 

class MAPPOTrainer:
    """MAPPO训练主模块"""

    def __init__(self, num_episodes=1000, max_steps=500):
        self.env = create_herding_env()
        self.num_episodes = num_episodes
        self.max_steps = max_steps

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"使用设备: {device}")

        # 先reset一次，确保model_manager已初始化
        obs, global_state = self.env.reset()

        self.agents = MultiAgentManager(
            num_agents=self.env.get_num_agents(),
            state_dim=self.env.get_observation_space_size(),
            action_dim=self.env.get_action_space_size(),
            global_state_dim=global_state.shape[0],
            max_acceleration=acceleration_max,
            device=device
        )

        self.rewards = []

    def collect_episode(self):
        """收集一个episode的经验"""
        trajectories = [{
            'states': [],
            'actions': [],
            'log_probs': [],
            'rewards': [],
            'dones': [],
            'global_states': []
        } for _ in range(self.env.get_num_agents())]

        observations, global_state = self.env.reset()
        total_reward = 0

        for _ in range(self.max_steps):
            actions, log_probs = self.agents.get_actions(observations)
            # 环境步进
            next_obs, next_global_state, rewards, dones, _ = self.env.step(actions)

            # 存储经验
            for i in range(self.env.get_num_agents()):
                trajectories[i]['states'].append(observations[i])
                trajectories[i]['actions'].append(actions[i])
                trajectories[i]['log_probs'].append(log_probs[i])
                trajectories[i]['rewards'].append(rewards[i])
                trajectories[i]['dones'].append(dones[i])
                trajectories[i]['global_states'].append(global_state)

            total_reward += sum(rewards)
            observations = next_obs
            global_state = next_global_state

            if any(dones):
                break

        return trajectories, total_reward

    def train(self):
        """主训练循环"""
        print(f"开始训练 {self.num_episodes} 个episodes...")

        os.makedirs("models", exist_ok=True)

        # 判断是否加载已有模型
        if PATH is not None and os.path.exists(PATH):
            print(f"检测到已有模型，正在加载: {PATH}")
            checkpoint = torch.load(PATH, map_location='cpu', weights_only=False)
            for agent, state_dict in zip(self.agents.agents, checkpoint['policy_state_dicts']):
                agent.policy.load_state_dict(state_dict)
            self.agents.value_function.load_state_dict(checkpoint['value_state_dict'])
            self.agents.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        else:
            print("未检测到已有模型，将从头开始训练。")

        for episode in range(self.num_episodes):
            trajectories, episode_reward = self.collect_episode()
            self.agents.update_all(trajectories)
            self.rewards.append(episode_reward)

            avg_reward = episode_reward / self.max_steps
            print(f"Episode {episode + 1}: 平均奖励 = {avg_reward:.3f}")

            if (episode + 1) % 100 == 0:
                save_path = os.path.join("models", f"mappo_checkpoint_ep{episode + 1}.pth")
                torch.save({
                    'policy_state_dicts': [agent.policy.state_dict() for agent in self.agents.agents],
                    'value_state_dict': self.agents.value_function.state_dict(),
                    'optimizer_state_dict': self.agents.optimizer.state_dict(),
                    'rewards': self.rewards
                }, save_path)

        print(f"训练完成! 最终平均奖励: {np.mean(self.rewards[-100:]):.3f}")

def main():
    trainer = MAPPOTrainer(num_episodes=2000, max_steps=500)
    trainer.train()
    trainer.env.save_step_rewards_to_excel("reward.xlsx")

if __name__ == "__main__":
    main()