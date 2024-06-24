# import
import gymnasium as gym
import numpy as np
from envs.real_tip import RealEnv
from utils.cmd import cmd, success_callback_new

class RealTIPRandomEnv(RealEnv):
    def __init__(self, render_mode=None):
        """ Inits parameters of RealTIPRandomEnv class.

        Args:
            render_mode (str, optional): mode of render. Defaults to None.
        """
        # dims    
        self.action_space_dim = 2
        self.observation_space_dim = 6

        # spaces
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(self.action_space_dim, ), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.observation_space_dim, ), dtype=np.float32)  
        # time
        self.total_time = 100
        self.WEIGHT = np.array([0, 0, 0.4, 0.2, 0.2, 0.1, 0.1])
       
    def make(self, frame_skip=25, init=None, render_mode=False):
        super().make(frame_skip, init, render_mode)
        self.fs_std = 2
        self.dt = frame_skip / 1000
        # set initial position
        self.init = init

# obs = [j0p, j1p, j2p, j0v, j1v, j2v, x, y, q, vx, vy, wz, j1f, j2f]
    
    def reset(self, seed=None):
        self.time_step = 0
        self.epi_reward = 0
        # randomize initial position
        self._position = [0, 0, 0]
        # self._position = [np.random.uniform(-0.05, 0.05), np.random.uniform(-0.01, 0.01), np.random.uniform(-0.01, 0.01)] if self.init is None else self.init
        # 1 deg = 0.017 rad // 0.01 rad = 0.57 deg

        # reset = {1: without randomization; 2: with randomization}
        obs_list = np.array(self.rws.sendCmd(cmd(step=self.frame_skip, reset=1, position=self._position, random_coefficient=0.15), success_callback_new)).astype(np.float32)  # reset sire
        # obs = [*obs_list, 0, 0] if self.observation_space_dim == 14 else obs_list
        obs = np.array(obs_list[0:6]).astype(np.float32)
        obs[0] = obs[0] - np.pi/2
        state = np.array(obs).astype(np.float32)
        self.obs_last = state   
        print('init_pos: ', self._position)

        return state, {}
    
    def cal_reward(self, obs, action):
        # r_ep = np.exp(- 5 * ((obs[6] - 0)**2 + (obs[7] - 0.725)**2))
        # r_ev = np.exp(- 0.2 * max(obs[9]**2, obs[10]**2)) 
        r_jp = np.exp(- 1 * max((obs[0])**2, obs[1]**2, obs[2]**2))
        r_jv = np.exp(- 0.01 * max(obs[3]**2, obs[4]**2, obs[5]**2))  # 0.01
        # r_ja = np.exp(- 0.00001 * max(((obs[4] - self.obs_last[4]) / self.dt)**2, ((obs[5] - self.obs_last[5]) / self.dt)**2))  
        torque = 1 - 1 * max(action[0]**2, action[1]**2)
        # torque_smooth = 1 - 1 * max((action[0] - self.obs_last[12])**2, (action[1] - self.obs_last[13])**2)

        # term = np.array([r_ep, r_ev, r_jp, r_jv, r_ja, torque, torque_smooth])

        # if (abs(obs[0] - 1.5708) >= 0.7854) or (abs(obs[1]) >= 1.9) or (abs(obs[2]) >= 1.9):  # motor pos restriction
        #     reward = -1
        # else:
        #     reward = np.dot(self.WEIGHT, term)
        reward = 0.6 * r_jp + 0.2 * r_jv + 0.2 * torque
        # print(term, reward)

        return reward
    
    def cal_isdone(self, obs):
        isdone = False
        y = 0.325 * np.cos(obs[0]) + 0.2 * np.cos(obs[0] + obs[1]) + 0.2 * np.cos(obs[0] + obs[1] + obs[2])
        if (
            (abs(obs[0]) >= 0.7854) or (abs(obs[1]) >= 1.9) or (abs(obs[2]) >= 1.9) or  # motor pos restriction
            (y <= 0.2) or
            # (abs(obs[6]) >= 0.4) or              # x offset check 
            # (obs[7] <= 0.2) or                   # y height check
            # (abs(obs[0] - 1.5708) >= 1.5708) or  # rpy check
            (self.time_step >= self.step_max)    # max step check
        ):   
            isdone = True

            # disp pos error
            # if (abs(obs[0] - 1.5708) >= 0.7854) :
            #     print("joint0 exceeds position restriction!")
            # elif (abs(obs[1]) >= 1.9):
            #     print("joint1 exceeds position restriction!")
            # elif (abs(obs[2]) >= 1.9):
            #     print("joint2 exceeds position restriction!")
                
            # disp episode information
            print('epi_step:', self.time_step, ', epi_reward:', self.epi_reward, '\n')

        return isdone  
    
    def step(self, action):
        #* randomize sensor data, torque and time step
        self.time_step += 1

        # randomize torque
        _action = self.MAX_TORQUE * action
        # _action = _action * np.random.uniform(0.8, 1.2)
        # randomize fs
        # _frame_skip = np.round(np.random.normal(self.frame_skip, self.fs_std))  
        # randomize delay
        # _delay = np.random.randint(0, 10)
        # send msg with randomization
        # msg = self.rws.sendCmd(cmd(action=_action, step=_frame_skip, delay=_delay), success_callback_new)  # simu with sire
        msg = self.rws.sendCmd(cmd(action=_action, step=self.frame_skip), success_callback_new)  # simu with sire
        
        #! 0605: modify action to _action in state
        # state = np.array([*msg, *action]).astype(np.float32)
        # state = np.array([*msg, *_action]).astype(np.float32) if self.observation_space_dim == 14 else np.array(msg).astype(np.float32)
        state = np.array(msg[0:6]).astype(np.float32)
        state[0] -= np.pi/2    
        reward = self.cal_reward(state, action)
        print(state, reward)
        self.epi_reward += reward
        isdone = self.cal_isdone(state)   

        # save last obs
        self.last_obs = state

        return state, reward, isdone, False, {}

    def render(self):
        return super().render()
    
    def close(self):
        return super().close()