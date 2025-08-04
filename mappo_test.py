import pygame
import torch
from mappo_env import create_herding_env
from mappo_model import MultiAgentManager
from config import *

MODEL_PATH = "models/mappo_checkpoint_ep1200.pth"  # 修改为你要加载的模型文件名

# 颜色定义
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED   = (255, 0, 0)
BLUE  = (0, 0, 255)
GREEN = (0, 255, 0)
GREY  = (180, 180, 180)

SCALE = 2  # 放大倍数

def draw_env(screen, env):
    screen.fill(WHITE)
    # 画目标区
    pygame.draw.circle(
        screen, GREEN,
        (int(env.target_center[0] * SCALE), int(env.target_center[1] * SCALE)),
        radius_target * SCALE, 2
    )
    # 画起始区
    pygame.draw.circle(
        screen, GREY,
        (int(env.start_center[0] * SCALE), int(env.start_center[1] * SCALE)),
        radius_start * SCALE, 1
    )
    # 画boids
    for boid in env.model_manager.boids:
        pos = (boid.position_now * SCALE).astype(int)
        pygame.draw.circle(screen, BLUE, pos, 2 * SCALE)  # 半径调小
    # 画herders
    for herder in env.model_manager.herders:
        pos = (herder.position_now * SCALE).astype(int)
        pygame.draw.circle(screen, RED, pos, 3 * SCALE)  # 半径调小
    pygame.display.flip()

def main():
    # 初始化环境
    env = create_herding_env()
    obs, global_state = env.reset()
    num_agents = env.get_num_agents()
    state_dim = env.get_observation_space_size()
    action_dim = env.get_action_space_size()
    global_state_dim = global_state.shape[0]

    # 加载模型
    checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
    agents = MultiAgentManager(
        num_agents=num_agents,
        state_dim=state_dim,
        action_dim=action_dim,
        global_state_dim=global_state_dim,
        device='cpu'
    )
    for agent, state_dict in zip(agents.agents, checkpoint['policy_state_dicts']):
        agent.policy.load_state_dict(state_dict)
    agents.value_function.load_state_dict(checkpoint['value_state_dict'])
    agents.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # 初始化pygame，窗口尺寸扩大两倍
    pygame.init()
    screen = pygame.display.set_mode((env.shape[0] * SCALE, env.shape[1] * SCALE))
    pygame.display.set_caption("MAPPO Herding Test")
    clock = pygame.time.Clock()

    running = True
    obs, global_state = env.reset()
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # 智能体决策
        actions, _ = agents.get_actions(obs)
        obs, global_state, rewards, dones, _ = env.step(actions)

        # 可视化
        draw_env(screen, env)

        # 控制速度
        clock.tick(30)

        if any(dones):
            pygame.time.wait(1000)
            obs, global_state = env.reset()

    pygame.quit()

if __name__ == "__main__":
    main()