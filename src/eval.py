# import
import numpy as np
import matplotlib.pyplot as plt
import torch as th
import pandas as pd
import time
from utils.registry import *
from utils.model import *
from utils.controller import *

# const
TARGET = [0, 0.725, np.pi/2, 0, 0]

class eval():
    """ Evaluates training model.
    """
    def __init__(self, env, task_name) -> None:
        """ Initializes the evaluation class.

        Args:
            env (environment): reinforcement learning environment
            task_name (str): name of model to be evaluated
        """
        self.env = env
        self.task_name = task_name
        self.dt = env.frame_skip / 1000
        pass

    def plot(self):
        """ Plots the results of the evaluation.
        """
        s_list = np.array(self.s_list)
        a_list = np.array(self.a_list)
        t = self.t
        r = self.r
        plt.figure(figsize=(24,8))

        plt.subplot(241)
        plt.plot(t, s_list[:,6])
        plt.plot(t, s_list[:,7])
        plt.axhline(y=TARGET[0], c='g', ls='--')  
        plt.axhline(y=TARGET[1], c='r', ls='--')
        plt.legend(['x', 'y', 'x_target', 'y_target'])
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
        s_list_9 = [s_list[0,9], *s_list[:,9]]
        s_list_10 = [s_list[0,10], *s_list[:,10]]
        plt.plot(t, (s_list[:,9] - s_list_9[0:-1])/self.dt)
        plt.plot(t, (s_list[:,10] - s_list_10[0:-1])/self.dt)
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
        plt.axhline(y=TARGET[2], c='g', ls='--')  
        plt.axhline(y=TARGET[3], c='r', ls='--')
        plt.legend(['joint 0', 'joint 1', 'joint 2', 'joint 0_target', 'joint 1_target', 'joint 2_target'])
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
        s_list_3 = [s_list[0,3], *s_list[:,3]]
        s_list_4 = [s_list[0,4], *s_list[:,4]]
        s_list_5 = [s_list[0,5], *s_list[:,5]]
        plt.plot(t, (s_list[:,3] - s_list_3[0:-1])/self.dt)
        plt.plot(t, (s_list[:,4] - s_list_4[0:-1])/self.dt)
        plt.plot(t, (s_list[:,5] - s_list_5[0:-1])/self.dt)
        plt.legend(['joint 0', 'joint 1', 'joint 2'])
        # plt.ylim([-200,200])
        plt.xlabel('time (s)')
        plt.ylabel('joint acceleration (rad/s2)')

        plt.subplot(248)
        plt.plot(t, r)
        plt.xlabel('time (s)')
        plt.ylabel('reward')
        plt.ylim([0,1])

        plt.savefig('./figures/' + self.task_name + '.png')
        plt.show()
    
    def plot_one_link(self):
        """ Plots the results of the one-link evaluation.
        """
        s_list = np.array(self.s_list)
        a_list = np.array(self.a_list)
        t = self.t
        r = self.r
        plt.figure(figsize=(12,8))

        plt.subplot(221)
        plt.plot(t, a_list[:,0])
        plt.legend(['joint 1'])
        plt.ylim([-10,10])
        plt.xlabel('time (s)')
        plt.ylabel('joint torque (Nm)')

        plt.subplot(222)
        plt.plot(t, s_list[:,0])
        plt.axhline(y=0, c='g', ls='--')  
        plt.legend(['joint 1'])
        plt.ylim([-np.pi/2, np.pi/2])
        plt.xlabel('time (s)')
        plt.ylabel('joint angle (rad)')

        plt.subplot(223)
        plt.plot(t, s_list[:,1])
        plt.legend(['joint 1'])
        # plt.ylim([-20,20])
        plt.xlabel('time (s)')
        plt.ylabel('joint velocity (rad/s)')

        plt.subplot(224)
        plt.plot(t, r)
        plt.xlabel('time (s)')
        plt.ylabel('reward')
        plt.ylim([0,1])

        plt.savefig('./figures/' + self.task_name + '.png')
        plt.show()

    def plot_two_link(self):
        """ Plots the results of the one-link evaluation.
        """
        s_list = np.array(self.s_list)
        a_list = np.array(self.a_list)
        t = self.t
        r = self.r
        plt.figure(figsize=(12,8))

        plt.subplot(221)
        plt.plot(t, a_list[:,0])
        plt.plot(t, a_list[:,1])
        plt.legend(['joint 1', 'joint 2'])
        plt.ylim([-10,10])
        plt.xlabel('time (s)')
        plt.ylabel('joint torque (Nm)')

        plt.subplot(222)
        plt.plot(t, s_list[:,0])
        plt.plot(t, s_list[:,1])
        plt.axhline(y=0, c='g', ls='--')  
        plt.legend(['joint 1', 'joint 2'])
        plt.ylim([-np.pi/2, np.pi/2])
        plt.xlabel('time (s)')
        plt.ylabel('joint angle (rad)')

        plt.subplot(223)
        plt.plot(t, s_list[:,2])
        plt.plot(t, s_list[:,3])
        plt.legend(['joint 1', 'joint 2'])
        # plt.ylim([-20,20])
        plt.xlabel('time (s)')
        plt.ylabel('joint velocity (rad/s)')

        plt.subplot(224)
        plt.plot(t, r)
        plt.xlabel('time (s)')
        plt.ylabel('reward')
        plt.ylim([0,1])

        plt.savefig('./figures/' + self.task_name + '.png')
        plt.show()

    def plot_6d_pos(self):

        s_list = np.array(self.s_list)
        a_list = np.array(self.a_list)
        xy_list = np.array(self.xy_list)
        t = self.t
        r = self.r
        plt.figure(figsize=(16,8))

        plt.subplot(231)
        plt.plot(t, a_list[:,0])
        plt.plot(t, a_list[:,1])
        plt.legend(['joint 1', 'joint 2'])
        plt.ylim([-10,10])
        plt.xlabel('time (s)')
        plt.ylabel('joint torque (Nm)')

        plt.subplot(232)
        plt.plot(t, s_list[:,0])
        plt.plot(t, s_list[:,1])
        plt.plot(t, s_list[:,2])
        plt.legend(['joint 0', 'joint 1', 'joint 2', 'joint 0_target', 'joint 1_target', 'joint 2_target'])
        plt.xlabel('time (s)')
        plt.ylabel('joint angle (rad)')
        # plt.ylim([-np.pi, np.pi])
        plt.ylim([-2, 2])

        plt.subplot(233)
        plt.plot(t, s_list[:,3])
        plt.plot(t, s_list[:,4])
        plt.plot(t, s_list[:,5])
        plt.legend(['joint 0', 'joint 1', 'joint 2'])
        # plt.ylim([-20,20])
        plt.xlabel('time (s)')
        plt.ylabel('joint velocity (rad/s)')
        plt.ylim([-20, 20])

        plt.subplot(234)
        s_list_3 = [s_list[0,3], *s_list[:,3]]
        s_list_4 = [s_list[0,4], *s_list[:,4]]
        s_list_5 = [s_list[0,5], *s_list[:,5]]
        plt.plot(t, (s_list[:,3] - s_list_3[0:-1])/self.dt)
        plt.plot(t, (s_list[:,4] - s_list_4[0:-1])/self.dt)
        plt.plot(t, (s_list[:,5] - s_list_5[0:-1])/self.dt)
        plt.legend(['joint 0', 'joint 1', 'joint 2'])
        # plt.ylim([-200,200])
        plt.xlabel('time (s)')
        plt.ylabel('joint acceleration (rad/s2)')
        plt.ylim([-200, 200])

        plt.subplot(235)
        plt.plot(t, xy_list[:,0])
        plt.plot(t, xy_list[:,1])
        plt.axhline(y=0, c='g', ls='--')  
        plt.axhline(y=0.725, c='r', ls='--')
        plt.legend(['end_x', 'end_y'])
        plt.ylim([-0.1, 0.8])
        plt.xlabel('time (s)')
        plt.ylabel('end position (m)')

        plt.savefig('./figures/' + self.task_name + '.png')
        plt.show()

    def plot_paper(self):
        # plt.rcParams['font.family'] = 'Times New Roman'  # 设置全局字体为 Times New Roman
        plt.rcParams['font.size'] = 16    
        s_list = np.array(self.s_list)
        a_list = np.array(self.a_list)
        xy_list = np.array(self.xy_list)
        t = self.t
        r = self.r
        plt.figure(figsize=(16,4))

        plt.subplot(141)
        plt.plot(t, a_list[:,0], linewidth=2)
        plt.plot(t, a_list[:,1], linewidth=2)
        plt.legend(['joint 1', 'joint 2'])
        plt.ylim([-18,18])
        plt.xlabel('time (s)')
        plt.ylabel('joint torque (Nm)')

        plt.subplot(142)
        plt.plot(t, s_list[:,0], linewidth=2)
        plt.plot(t, s_list[:,1], linewidth=2)
        plt.plot(t, s_list[:,2], linewidth=2)
        plt.legend(['joint 0', 'joint 1', 'joint 2', 'joint 0_target', 'joint 1_target', 'joint 2_target'])
        plt.xlabel('time (s)')
        plt.ylabel('joint angle (rad)')
        # plt.ylim([-np.pi, np.pi])
        plt.ylim([-1.5, 1.5])
        
        plt.subplot(143)
        plt.plot(t, s_list[:,3], linewidth=2)
        plt.plot(t, s_list[:,4], linewidth=2)
        plt.plot(t, s_list[:,5], linewidth=2)
        plt.legend(['joint 0', 'joint 1', 'joint 2'])
        # plt.ylim([-20,20])
        plt.xlabel('time (s)')
        plt.ylabel('joint velocity (rad/s)')
        plt.ylim([-20, 20])

        plt.subplot(144)
        plt.plot(t, xy_list[:,0], linewidth=2)
        plt.plot(t, xy_list[:,1], linewidth=2)
        plt.plot(t, self.traj_x, linewidth=2)
        plt.plot(t, self.traj_y, linewidth=2)
        plt.axhline(y=0, c='g', ls='--')  
        plt.axhline(y=0.6, c='r', ls='--')
        # plt.legend(['end_x', 'end_y'])
        plt.ylim([-0.2, 0.8])
        plt.xlabel('time (s)')
        plt.ylabel('end position (m)')

        # plt.subplots_adjust(wspace=0.4)
        plt.tight_layout()
        plt.savefig('./figures/' + self.task_name + '.png')
        plt.show()

    def save_xlsx(self, task_name):
        s_data = pd.DataFrame(self.s_list, columns=['joint1', 'joint2', 'joint3', 'velocity1', 'velocity2', 'velocity3'])
        a_data = pd.DataFrame(self.a_list, columns=['torque1', 'torque2'])
        # s_data = pd.DataFrame(self.s_list)
        # a_data = pd.DataFrame(self.a_list)
        xy_data = pd.DataFrame(self.xy_list, columns=['x', 'y'])
        # data = pd.concat([s_data, a_data, xy_data], axis=1)
        # data.to_excel('RL_' + task_name + '.xlsx', index=False)
        traj_x = pd.DataFrame(self.traj_x, columns=['traj_x'])
        traj_y = pd.DataFrame(self.traj_y, columns=['traj_y'])
        data = pd.concat([s_data, a_data, xy_data, traj_x, traj_y], axis=1)
        data.to_excel('RL_traj.xlsx', index=False)
        print('RL_' + task_name + '.xlsx save!')

    def eval(self):
        """ Evaluates performance of trained model in sire.

        Args:
            env (obj): instance of Env class
            task_name (str): name of task
            net_dim (list): dimension of net layers
        """
        self.t, self.r = [], []
        self.s_list = []
        self.a_list = []
        self.xy_list = []
        env = self.env
        task_name = self.task_name
        model = TIPModel(l1=0.2, l2=0.2, l3=0.2)

        try:
            policy1 = th.jit.load('./saves/traced_actor/' + task_name + '_traced.pt')
        except:
            print("invalid eval name")

        state, info = env.reset()  # init state
        print(state)
        isdone = False 
        score = 0
        step = 0
        a = [np.array([0, 0])] * 10
        s = [np.array([0, 0, 0, 0, 0, 0])] * 10

        # load trained model
        # trained_actor = torch.load('./saves/actor/' + task_name + '.pt')    
        # policy = Policy(trained_actor, env.observation_space_dim, net_dim)
        policy2 = th.jit.load('./saves/traced_actor/111018_tip_traced.pt')

        self.traj_x = []
        self.traj_y = []

        while not isdone:
            # if step % 20 == 1:
            #     print(step)
            #     time.sleep(8)
            step += 1
            # if step == 2:
                # time.sleep(5)
            # time.sleep(self.dt/2)
            # action = policy.state_to_action(state)  # actor net forward propagation
            
            # policy: tensor(1, 14) -> tensor(1, 2)
            # if step < 11 / self.dt:
            #     action = policy1(th.from_numpy(state.reshape(1,-1))).numpy()[0]
            # else:
            #     action = policy2(th.from_numpy(state.reshape(1,-1))).numpy()[0]

            # # trajectory
            if 0 <= step * self.dt and step * self.dt < 2:
                action = np.array([0,0])
                self.traj_x.append(0)
                self.traj_y.append(0.6)
            if 2 <= step * self.dt and step * self.dt < 4:
                p = th.jit.load('./saves/traced_actor/0224_target_point_0.1_0.5_integral_2_traced.pt')
                action = p(th.from_numpy(state.reshape(1,-1))).detach().numpy()[0]
                self.traj_x.append(0.1)
                self.traj_y.append(0.5)
            elif 4 <= step * self.dt and step * self.dt < 6:
                p = th.jit.load('./saves/traced_actor/traj_0.15_0.5_traced.pt')
                action = p(th.from_numpy(state.reshape(1,-1))).detach().numpy()[0]
                self.traj_x.append(0.15)
                self.traj_y.append(0.5)
            elif 6 <= step * self.dt and step * self.dt < 8:
                p = th.jit.load('./saves/traced_actor/traj_0.1_0.55_traced.pt')
                action = p(th.from_numpy(state.reshape(1,-1))).detach().numpy()[0]
                self.traj_x.append(0.1)
                self.traj_y.append(0.55)
            elif 8 <= step * self.dt and step * self.dt < 10:
                p = th.jit.load('./saves/traced_actor/0.05_0.5_3_traced.pt')
                action = p(th.from_numpy(state.reshape(1,-1))).detach().numpy()[0]
                self.traj_x.append(0.05)
                self.traj_y.append(0.5)
            elif 10 <= step * self.dt and step * self.dt < 12:
                p = th.jit.load('./saves/traced_actor/0.1_0.45_integral4_traced.pt')
                action = p(th.from_numpy(state.reshape(1,-1))).detach().numpy()[0]
                self.traj_x.append(0.1)
                self.traj_y.append(0.45)
            elif 12 <= step * self.dt and step * self.dt < 14:
                p = th.jit.load('./saves/traced_actor/task1_0.1_2_traced.pt')
                action = p(th.from_numpy(state.reshape(1,-1))).detach().numpy()[0]
                self.traj_x.append(0)
                self.traj_y.append(0.6)
            elif 14 <= step * self.dt and step * self.dt < 16:
                p = th.jit.load('./saves/traced_actor/0224_target_point_0.1_0.5_integral_2_traced.pt')
                action = -p(th.from_numpy(-state.reshape(1,-1))).detach().numpy()[0]
                self.traj_x.append(-0.1)
                self.traj_y.append(0.5)
            elif 16 <= step * self.dt and step * self.dt < 18:
                p = th.jit.load('./saves/traced_actor/0.15_0.5_5_traced.pt')
                action = -p(th.from_numpy(-state.reshape(1,-1))).detach().numpy()[0]
                self.traj_x.append(-0.15)
                self.traj_y.append(0.5)
            elif 18 <= step * self.dt and step * self.dt < 20:
                p = th.jit.load('./saves/traced_actor/0.1_0.55_3_traced.pt')
                action = -p(th.from_numpy(-state.reshape(1,-1))).detach().numpy()[0]
                self.traj_x.append(-0.1)
                self.traj_y.append(0.55)
            elif 20 <= step * self.dt and step * self.dt < 22:
                p = th.jit.load('./saves/traced_actor/0.05_0.5_3_traced.pt')
                action = -p(th.from_numpy(-state.reshape(1,-1))).detach().numpy()[0]
                self.traj_x.append(-0.05)
                self.traj_y.append(0.5)
            elif 22 <= step * self.dt and step * self.dt < 24:
                p = th.jit.load('./saves/traced_actor/0.1_0.45_integral4_traced.pt')
                action = -p(th.from_numpy(-state.reshape(1,-1))).detach().numpy()[0]
                self.traj_x.append(-0.1)
                self.traj_y.append(0.45)
            elif 24 <= step * self.dt and step * self.dt <= 26:
                p = th.jit.load('./saves/traced_actor/task1_0.1_2_traced.pt')
                action = p(th.from_numpy(state.reshape(1,-1))).detach().numpy()[0]
                self.traj_x.append(0)
                self.traj_y.append(0.6)
        
            # action = policy1(th.from_numpy(state.reshape(1,-1))).detach().numpy()[0]

            # print(step)
            # print("state: ", state)
            # print("action: ", action)

            # a.append(action)
            # print("nn_output:", action)
            # action = np.mean(a[-5:], axis = 0)
            # print("t_cmd:", action)
            state, reward, isdone, truncated, info = env.step(action)

            # state, reward, isdone, truncated, info = env.step(action)

            # print('\nstep: ', step)
            # print('state: ', state)
            # print('action: ', action)

            # print action
            x, y, q = model.forward_kinematics(*state[:3])
            # print(x,y,*state[:3])
            self.r.append(reward)
            self.t.append(step * env.frame_skip / 1000)
            # self.s_list.append(state)
            self.s_list.append([*state[:3], *state[3:] * 10])
            self.a_list.append(env.last_action)
            self.xy_list.append([x,y])

            score += reward

        # choose plot function according to self.task
        if "one_link" in self.task_name:
            self.plot_one_link()
        elif "two_link" in self.task_name:
            self.plot_two_link()
        else:
            self.plot_paper()
        self.save_xlsx(task_name)

        env.close()

if __name__ == '__main__':
    
    env = env_registry("real_two_link")
    task_name = "0605_two_link_1e6"
    eval(env, task_name).eval()