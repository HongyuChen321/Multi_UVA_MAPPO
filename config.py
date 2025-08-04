"""该文件用于参数配置"""

"""环境参数配置"""
env_shape = (300, 300)
radius_target = 20
radius_start = 25

"""boids模型参数配置"""
a_separation, a_alignment, a_cohesion, a_v_boid, a_v_h2b = 100, 0.05, 0.01, 0.5, 600
distance_separation = 5  # 降低检测范围

"""速度限制"""
v_herder_max = 0.8
v_boid_max = 0.6
acceleration_max = 0.2