# import
from utils.rl_utils import *
import matplotlib.pyplot as plt
from SireGymEnv import SireGymEnv

def eval(env, task_name, net_dim):

    state, info = env.reset()  # 初始状态
    isdone = False 
    score = 0
    step = 0
    
    # 加载训练好的模型
    trained_actor = torch.load('./actor/' + task_name + '.pt')    
    policy = Policy(trained_actor, net_dim)

    # 测试
    while not isdone:
        step += 1
        # action = policy.state_to_action(state)  # 自定义actor网络前向传播
        action = [0.01, 0]
        state, reward, isdone, truncated, info = env.step(action=action)

        print('\nstep: ', step)
        print('state: ', state)
        print('action: ', action)
        
        score += reward
    env.close()

env = SireGymEnv()
env.make(frame_skip=25)
task_name = '1128_td3_2e5_25f'
net_dim = [128, 128]
eval(env, task_name, net_dim)
