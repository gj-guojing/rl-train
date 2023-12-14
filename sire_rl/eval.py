# import
from utils.rl_utils import *
import matplotlib.pyplot as plt
from SireGymEnv import SireGymEnv
from TargetGymEnv import TargetGymEnv

def eval(env, task_name, net_dim):
    """to evaluate the performance of the trained model in sire

    Args:
        env (obj): instance of Env class
        task_name (str): name of task
        net_dim (list): dimension of net layers
    """
    state, info = env.reset()  # init state
    isdone = False 
    score = 0
    step = 0
    
    # load trained model
    trained_actor = torch.load('./actor/' + task_name + '.pt')    
    policy = Policy(trained_actor, 
                    env.observation_space_dim, 
                    net_dim)

    # test with simulink
    # action = [0, 0]  # 1 step delay

    # plot 
    t, r = [], []
    s_list = []
    a_list = []

    while not isdone:
        step += 1
        action = policy.state_to_action(state)  # actor net forward propagation
        state, reward, isdone, truncated, info = env.step(action=action)
    
        # action = [-0.01, 0]
        print('\nstep: ', step)
        print('state: ', state)
        print('action: ', action)

        # print action
        r.append(reward)
        t.append(step*0.025)
        s_list.append(state)
        a_list.append(10*action)

        score += reward
        # action = [-0.01, 0]  # 1 step daley

    # plot
    s_list = np.array(s_list)
    a_list = np.array(a_list)
    plt.figure(figsize=(12,8))
    plt.subplot(221)
    plt.plot(t, s_list[:,0])
    plt.plot(t, s_list[:,1])
    plt.legend(['x', 'y'])
    plt.xlabel('time (s)')
    plt.ylabel('end (m)')
    plt.subplot(222)
    plt.plot(t, s_list[:,6])
    plt.plot(t, s_list[:,7])
    plt.legend(['joint 1', 'joint 2'])
    plt.xlabel('time (s)')
    plt.ylabel('angle (rad)')
    plt.subplot(223)
    plt.plot(t, a_list[:,0])
    plt.plot(t, a_list[:,1])
    plt.legend(['joint 1', 'joint 2'])
    plt.xlabel('time (s)')
    plt.ylabel('torque (Nm)')
    plt.subplot(224)
    plt.plot(t, r)
    plt.xlabel('time (s)')
    plt.ylabel('reward')
    plt.show()

    env.close()

if __name__ == '__main__':
    # env = SireGymEnv()
    # env.make(frame_skip=25)
    env = TargetGymEnv()
    env.make(frame_skip=25, target = [0, 1.1])
    task_name = '1213_1e6_mod_rew3'
    net_dim = [64, 64]
    eval(env, task_name, net_dim)