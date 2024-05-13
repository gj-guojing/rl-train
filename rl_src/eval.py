# import
import matplotlib.pyplot as plt
from utils.net import *
from utils.registry import *
from utils.model import *

def eval(env, task_name, net_dim):
    """ Evaluates performance of trained model in sire.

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
    trained_actor = torch.load('./saves/actor/' + task_name + '.pt')    
    policy = Policy(trained_actor, env.observation_space_dim, net_dim)

    # test with simulink
    # action = [0, 0]  # 1 step delay

    # plot 
    t, r = [], []
    s_list = []
    a_list = []

    while not isdone:
        step += 1
        action = policy.state_to_action(state)  # actor net forward propagation
        # state, reward, isdone, truncated, info = env.step(action*np.random.uniform(0.5,1.5) + np.random.uniform(-0.2,0.2)) # random eval
        state, reward, isdone, truncated, info = env.step(action)

        # action = [-0.01, 0]
        # print('\nstep: ', step)
        # print('state: ', state)
        # print('action: ', action)

        # print action
        r.append(reward)
        t.append(step * env.frame_skip / 1000)
        s_list.append(state)
        a_list.append(action * env.torque)

        score += reward
        # action = [-0.01, 0]  # 1 step daley

    # plot
    # # target
    # s_list = np.array(s_list)
    # a_list = np.array(a_list)
    # plt.figure(figsize=(12,12))
        
    # plt.subplot(321)
    # plt.plot(t, s_list[:,0])
    # plt.plot(t, s_list[:,1])
    # plt.axhline(y=env.target[0], c='g', ls='--')  
    # plt.axhline(y=env.target[1], c='r', ls='--')
    # plt.legend(['x', 'y', 'x_target', 'y_target'])
    # plt.xlabel('time (s)')
    # plt.ylabel('end position (m)')
        
    # plt.subplot(322)
    # plt.plot(t, s_list[:,3])
    # plt.plot(t, s_list[:,4])
    # plt.legend(['x', 'y'])
    # plt.ylim([-5,5])
    # plt.xlabel('time (s)')
    # plt.ylabel('end velocity (m/s)')
        
    # plt.subplot(323)
    # plt.plot(t, s_list[:,2] - s_list[:,6] - s_list[:,7])
    # plt.plot(t, s_list[:,6])
    # plt.plot(t, s_list[:,7])
    # plt.legend(['joint 0', 'joint 1', 'joint 2'])
    # plt.xlabel('time (s)')
    # plt.ylabel('joint angle (rad)')
        
    # plt.subplot(324)
    # plt.plot(t, s_list[:,5] - s_list[:,8] - s_list[:,9])
    # plt.plot(t, s_list[:,8])
    # plt.plot(t, s_list[:,9])
    # plt.legend(['joint 0', 'joint 1', 'joint 2'])
    # plt.ylim([-20,20])
    # plt.xlabel('time (s)')
    # plt.ylabel('joint velocity (rad/s)')
        
    # plt.subplot(325)
    # plt.plot(t, a_list[:,0])
    # plt.plot(t, a_list[:,1])
    # plt.legend(['joint 1', 'joint 2'])
    # plt.ylim([-10,10])
    # plt.xlabel('time (s)')
    # plt.ylabel('joint torque (Nm)')
        
    # plt.subplot(326)
    # plt.plot(t, r)
    # plt.xlabel('time (s)')
    # plt.ylabel('reward')
    # plt.ylim([0,1])
    # plt.savefig('./figures/' + task_name + '.png')
    # plt.show()
    
    # real target
    s_list = np.array(s_list)
    a_list = np.array(a_list)
    plt.figure(figsize=(24,8))

    plt.subplot(241)
    plt.plot(t, s_list[:,6])
    plt.plot(t, s_list[:,7])
    # plt.axhline(y=env.target[0], c='g', ls='--')  
    # plt.axhline(y=env.target[1], c='r', ls='--')
    # plt.legend(['x', 'y', 'x_target', 'y_target'])
    plt.legend(['x', 'y'])
    plt.xlabel('time (s)')
    plt.ylabel('end position (m)')

    plt.subplot(242)
    plt.plot(t, s_list[:,9])
    plt.plot(t, s_list[:,10])
    plt.legend(['v_x', 'v_y'])
    plt.ylim([-5,5])
    plt.xlabel('time (s)')
    plt.ylabel('end velocity (m/s)')

    plt.subplot(243)
    s_list_9 = [0, *s_list[:,9]]
    s_list_10 = [0, *s_list[:,10]]
    plt.plot(t, (s_list[:,9] - s_list_9[0:-1])/0.025)
    plt.plot(t, (s_list[:,10] - s_list_10[0:-1])/0.025)
    plt.legend(['a_x', 'a_y'])
    # plt.ylim([-20,20])
    plt.xlabel('time (s)')
    plt.ylabel('end acceleration (m/s2)')
    
    plt.subplot(244)
    plt.plot(t, a_list[:,0])
    plt.plot(t, a_list[:,1])
    plt.legend(['joint 1', 'joint 2'])
    plt.ylim([-10,10])
    plt.xlabel('time (s)')
    plt.ylabel('joint torque (Nm)')

    plt.subplot(245)
    plt.plot(t, s_list[:,0])
    plt.plot(t, s_list[:,1])
    plt.plot(t, s_list[:,2])
    plt.legend(['joint 0', 'joint 1', 'joint 2'])
    plt.xlabel('time (s)')
    plt.ylabel('joint angle (rad)')

    plt.subplot(246)
    plt.plot(t, s_list[:,3])
    plt.plot(t, s_list[:,4])
    plt.plot(t, s_list[:,5])
    plt.legend(['joint 0', 'joint 1', 'joint 2'])
    # plt.ylim([-20,20])
    plt.xlabel('time (s)')
    plt.ylabel('joint velocity (rad/s)')

    plt.subplot(247)
    s_list_3 = [0, *s_list[:,3]]
    s_list_4 = [0, *s_list[:,4]]
    s_list_5 = [0, *s_list[:,5]]
    plt.plot(t, (s_list[:,3] - s_list_3[0:-1])/0.025)
    plt.plot(t, (s_list[:,4] - s_list_4[0:-1])/0.025)
    plt.plot(t, (s_list[:,5] - s_list_5[0:-1])/0.025)
    plt.legend(['joint 0', 'joint 1', 'joint 2'])
    # plt.ylim([-200,200])
    plt.xlabel('time (s)')
    plt.ylabel('joint acceleration (rad/s2)')

    plt.subplot(248)
    plt.plot(t, r)
    plt.xlabel('time (s)')
    plt.ylabel('reward')
    plt.ylim([0,1])

    plt.savefig('./figures/' + task_name + '.png')
    plt.show()

    env.close()

if __name__ == '__main__':
    # register env
    env = env_registry('target', target=[0.2, 0.7])
    task_name = '010622_target_[0.2,0.7]]'
    net_dim = [64, 64]
    eval(env, task_name, net_dim)