# import
from utils.rl_utils import *
import matplotlib.pyplot as plt
from SireGymEnv import SireGymEnv
from TargetGymEnv import TargetGymEnv

def eval_with_target(env, task_name, net_dim):

    state, info = env.reset()  # 初始状态
    # state_with_target = np.array([*state, *target]).astype(np.float32)
    isdone = False 
    score = 0
    step = 0
    
    # 加载训练好的模型
    trained_actor = torch.load('./actor/' + task_name + '.pt')    
    policy = Policy(trained_actor, env.observation_space_dim, net_dim)

    # 测试
    # action = [0, 0]  # 1 step delay
    while not isdone:
        step += 1
        action = policy.state_to_action(state)  # 自定义actor网络前向传播
        state, reward, isdone, truncated, info = env.step(action=action)
        # state_with_target = np.array([*state, *target]).astype(np.float32)
    
        # action = [-0.01, 0]
        print('\nstep: ', step)
        print('state: ', state)
        print('action: ', action)

        score += reward
        # action = [-0.01, 0]  # 1 step daley
    env.close()

env = TargetGymEnv()
env.make(frame_skip=25,target = [0, 1.1])
task_name = '1211_25f_[0,1.1]_5e5_0.5_1'
net_dim = [64, 64]
eval_with_target(env, task_name, net_dim)
