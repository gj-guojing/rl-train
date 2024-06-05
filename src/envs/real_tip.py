# import
import numpy as np
from envs.real import RealEnv
from utils.cmd import cmd, success_callback_new

class RealTIPEnv(RealEnv):
    def __init__(self, render_mode=None):
        super().__init__(render_mode)

    def make(self, frame_skip=25, init=None, render_mode=False):
        super().make(frame_skip, init, render_mode)
    
    def reset(self, seed=None):
        # self.obs, _info = super().reset(seed)
        # state = np.array([*self.obs, *self.obs]).astype(np.float32)
        obs, _info = super().reset(seed)
        state = np.array(obs).astype(np.float32)
        
        return state, {}
    
    def cal_reward(self, obs, action):
        # rpy_penalty = - 0.2 * (obs[0] + obs[1] + obs[2] - 1.5708)**2
        # joint_penalty = - 0.2 * ((obs[0] - 1.5708)**2 + obs[1]**2 + obs[2]**2)
        # height_penalty = - 5 * ((obs[6] - 0)**2 + (obs[7] - 0.725)**2)
        # torque_penalty = - 0.5 * (action[0]**2 + action[1]**2)
        # reward = joint_penalty + height_penalty + torque_penalty + self.step_reward
        # print(obs[0:3], joint_penalty, height_penalty, torque_penalty, reward)

        # end = np.exp(- 20 * ((obs[6] - 0)**2 + (obs[7] - 0.725)**2))
        # joint = np.exp(- 2 * ((obs[0] - 1.5708)**2 + obs[1]**2 + obs[2]**2))
        # torque = 1 - 0.5 * (action[0]**2 + action[1]**2)
        # velocity = np.exp(- 0.05 * (obs[3]**2 + obs[4]**2 + obs[5]**2))

        end = np.exp(- 10 * ((obs[6] - 0)**2 + (obs[7] - 0.725)**2))
        joint = np.exp(- 1 * max((obs[0] - 1.5708)**2, obs[1]**2, obs[2]**2))
        torque = 1 - 2 * max(action[0]**2, action[1]**2)
        velocity = np.exp(- 0.2 * max(obs[3]**2, obs[4]**2, obs[5]**2))       

        weight = np.array([0.3, 0.3, 0.2, 0.2])
        term = np.array([end, joint, torque, velocity])
        reward = np.dot(weight, term) 
        print('%.5f' % term[0], '%.5f' % term[1], '%.5f' % term[2], '%.5f' % term[3])

        return reward
    
    def cal_isdone(self, obs):
        isdone = False
        if (
            (abs(obs[6]) >= 0.4)                   # x offset check
            or (obs[7] <= 0.2)                     # y height check
            # or (abs(obs[2] - 1.5708) >= 1.5708)  # rpy check
            or (self.time_step >= self.step_max)   # max step check
        ):   
            isdone = True
            print('epi_step:', self.time_step, '  epi_reward:', self.epi_reward)

        return isdone  
    
    def step(self, action):
        self.time_step += 1
        action_ = self.MAX_TORQUE * action  # real torque
        msg = self.rws.sendCmd(cmd(action_, self.frame_skip, 0), success_callback_new)  # simu with sire
        # self.obs_ = [*msg, *action]  # dim=14
        # state = np.array([*self.obs_, *self.obs]).astype(np.float32)  # dim=28
        state = np.array([*msg, *action]).astype(np.float32)
        reward = self.cal_reward(state, action)
        self.epi_reward += reward
        isdone = self.cal_isdone(state)   
        # update to save obs buffer
        # self.obs = self.obs_

        return state, reward, isdone, False, {}

    def render(self):
        return super().render()
    
    def close(self):
        return super().close()