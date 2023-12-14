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
    policy = Policy(trained_actor, env.observation_space_dim, net_dim)

    # 测试
    # action = [0, 0]  # 1 step delay

    # print action
    t, r = [], []
    state_list = []
    action_list = []

    while not isdone:
        step += 1
        action = policy.state_to_action(state)  # 自定义actor网络前向传播
        state, reward, isdone, truncated, info = env.step(action=action)
    
        # action = [-0.01, 0]
        print('\nstep: ', step)
        print('state: ', state)
        print('action: ', action)

        # print action
        r.append(reward)
        t.append(step*0.025)
        state_list.append(state)
        action_list.append(10*action)

        score += reward
        # action = [-0.01, 0]  # 1 step daley

    # print action
    state_list = np.array(state_list)
    action_list = np.array(action_list)
    plt.figure(figsize=(12,8))
    plt.subplot(221)
    plt.plot(t, state_list[:,0])
    plt.plot(t, state_list[:,1])
    plt.legend(['x', 'y'])
    plt.xlabel('time (s)')
    plt.ylabel('end (m)')
    plt.subplot(222)
    plt.plot(t, state_list[:,6])
    plt.plot(t, state_list[:,7])
    plt.legend(['joint 1', 'joint 2'])
    plt.xlabel('time (s)')
    plt.ylabel('angle (rad)')
    plt.subplot(223)
    plt.plot(t, action_list[:,0])
    plt.plot(t, action_list[:,1])
    plt.legend(['joint 1', 'joint 2'])
    plt.xlabel('time (s)')
    plt.ylabel('torque (Nm)')
    plt.subplot(224)
    plt.plot(t, r)
    plt.xlabel('time (s)')
    plt.ylabel('reward')
    plt.show()

    env.close()

# env = SireGymEnv()
# env.make(frame_skip=25)
# task_name = '1204_25f'
# net_dim = [64, 64]
# eval(env, task_name, net_dim)
