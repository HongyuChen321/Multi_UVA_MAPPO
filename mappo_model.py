import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Normal

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, max_acceleration=1.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128), 
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.max_acc = max_acceleration
        
    def forward(self, state):
        mean = torch.tanh(self.net(state)) * self.max_acc
        std = torch.exp(self.log_std.clamp(-2, 2))
        return Normal(mean, std)
    
    def act(self, state):
        dist = self.forward(state)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob

class ValueNetwork(nn.Module):
    def __init__(self, global_state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(global_state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    
    def forward(self, global_state):
        return self.net(global_state).squeeze(-1)

class MAPPOAgent:
    def __init__(self, state_dim, action_dim, max_acceleration=1.0, device=None):
        self.device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.policy = PolicyNetwork(state_dim, action_dim, max_acceleration).to(self.device)
        
    def get_action(self, state):
        if not isinstance(state, torch.Tensor):
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action, log_prob = self.policy.act(state)
        return action.cpu().numpy().flatten(), log_prob.cpu().item()
    
    def get_action_and_logprob(self, state):
        if not isinstance(state, torch.Tensor):
            state = torch.FloatTensor(state).to(self.device)
        dist = self.policy(state)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob, dist

class MultiAgentManager:
    def __init__(self, num_agents, state_dim, action_dim, global_state_dim, device=None, **kwargs):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        self.agents = [MAPPOAgent(state_dim, action_dim, device=device, **kwargs) 
                      for _ in range(num_agents)]
        self.value_function = ValueNetwork(global_state_dim).to(device)
        # 优化器包含所有策略网络和全局价值网络参数
        policy_params = []
        for agent in self.agents:
            policy_params += list(agent.policy.parameters())
        self.optimizer = torch.optim.Adam(
            policy_params + list(self.value_function.parameters()), lr=3e-4
        )
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.clip_ratio = 0.2

    def get_actions(self, states):
        actions, log_probs = [], []
        for i, agent in enumerate(self.agents):
            action, log_prob = agent.get_action(states[i])
            actions.append(action)
            log_probs.append(log_prob)
        return np.array(actions), np.array(log_probs)
    
    def compute_gae(self, rewards, values, dones):
        if len(rewards) == 0:
            return [], []
        advantages = np.zeros(len(rewards))
        gae = 0
        for i in reversed(range(len(rewards))):
            if i == len(rewards) - 1:
                next_value = 0.0 if dones[i] else (values[i] if i < len(values) else 0.0)
            else:
                next_value = values[i + 1] if i + 1 < len(values) else 0.0
            current_value = values[i] if i < len(values) else 0.0
            current_done = dones[i] if i < len(dones) else True
            delta = rewards[i] + self.gamma * next_value * (1 - int(current_done)) - current_value
            gae = delta + self.gamma * self.gae_lambda * (1 - int(current_done)) * gae
            advantages[i] = gae
        returns = advantages + values[:len(advantages)]
        return returns.tolist(), advantages.tolist()

    def update_all(self, trajectories_list):
        # 每个traj应包含：states, actions, log_probs, rewards, dones, global_states
        batch_states = []
        batch_actions = []
        batch_log_probs = []
        batch_rewards = []
        batch_dones = []
        batch_global_states = []
        traj_lens = []
        for i, traj in enumerate(trajectories_list):
            if len(traj['states']) > 0:
                batch_states.append(traj['states'])
                batch_actions.append(traj['actions'])
                batch_log_probs.append(traj['log_probs'])
                batch_rewards.append(traj['rewards'])
                batch_dones.append(traj['dones'])
                batch_global_states.append(traj['global_states'])
                traj_lens.append(len(traj['states']))
        if len(batch_states) == 0:
            return
        # 拼接所有智能体的数据
        states = np.concatenate(batch_states, axis=0)
        actions = np.concatenate(batch_actions, axis=0)
        log_probs = np.concatenate(batch_log_probs, axis=0)
        rewards = np.concatenate(batch_rewards, axis=0)
        dones = np.concatenate(batch_dones, axis=0)
        global_states = np.concatenate(batch_global_states, axis=0)
        # 转为Tensor
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(log_probs).to(self.device)
        global_states = torch.FloatTensor(global_states).to(self.device)
        # 计算全局value
        with torch.no_grad():
            values = self.value_function(global_states)
            values_cpu = values.cpu().numpy()
        returns, advantages = self.compute_gae(rewards, values_cpu, dones)
        if not returns or not advantages:
            return
        returns = torch.FloatTensor(returns).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        if advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        # PPO更新
        traj_len = traj_lens[0]  # 假设每个agent采集长度一致
        total_loss = 0
        for epoch in range(2):
            total_loss = 0
            for i, agent in enumerate(self.agents):
                start = i * traj_len
                end = (i + 1) * traj_len
                agent_states = states[start:end]
                agent_actions = actions[start:end]
                agent_old_log_probs = old_log_probs[start:end]
                agent_advantages = advantages[start:end]
                agent_returns = returns[start:end]
                dist = agent.policy(agent_states)
                new_log_probs = dist.log_prob(agent_actions).sum(-1)
                ratio = (new_log_probs - agent_old_log_probs).exp()
                surr1 = ratio * agent_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * agent_advantages
                policy_loss = -torch.min(surr1, surr2).mean() - 0.01 * dist.entropy().mean()
                total_loss += policy_loss
            # 全局value网络损失
            current_values = values if epoch == 0 else self.value_function(global_states)
            value_loss = 0.5 * F.mse_loss(current_values, returns)
            total_loss += value_loss
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for agent in self.agents for p in agent.policy.parameters()] + list(self.value_function.parameters()), 0.5
            )
            self.optimizer.step()