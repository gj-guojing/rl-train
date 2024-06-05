# import
import gymnasium as gym
import websocket as ws
import numpy as np
from utils.cmd import RobotSocket, cmd, success_callback
from utils.model import adjust_angle

class BaseEnv(gym.Env):
    """ Inherits gym environment class.
    Implements basic functions of reinforcement learning environment.

    Args:
        gym (obj): standard API for reinforcement learning
    """    
    def __init__(self, render_mode=None):
        """ Inits parameters of BaseEnv.

        Args:
            render_mode (str, optional): mode of render. Defaults to None.
        """
        # dims    
        self.action_space_dim = 2
        self.observation_space_dim = 12
        # spaces
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(self.action_space_dim, ), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.observation_space_dim, ), dtype=np.float32)  
        # time
        self.total_time = 10

    def make(self, frame_skip=25, init=None, render_mode=False):
        """ Connects with sire and set parameters of dynamics simulation.

        Args:
            frame_skip (int, optional): length of a time step. Defaults to 25.
            render_mode (bool, optional): mode of render. Defaults to False.
        """
        # websocket connect
        self.websocket = ws.WebSocket()
        self.websocket.connect("ws://127.0.0.1:5868")
        self.rws = RobotSocket(self.websocket)      
        # set frame skip and step
        self.frame_skip = frame_skip
        self.step_max = int(1e3 * self.total_time / frame_skip)
        self.step_reward = 1  # to be modified
        # set max torque
        self.torque = 10
        # render
        if render_mode:
            self.render()

# -------------------------------------------------------------------------------------------------------
# model:
                                    
#                                        * (body)
#                                       /
#                                      /  link_3
#                            joint_2  o
#                                    /
#                                   /  link_2
#                         joint_1  o                           y
#                                 /                            ^
#                                /  link_1                     | 
#                      joint_0  o                              *---> x
#                             ground

# -------------------------------------------------------------------------------------------------------

# action = [motion_0 (joint_1), motion_1 (joint_2)]

# obs = [general_motion_x, general_motion_y, general_motion_yaw,
#        general_motion_v_x, general_motion_v_y, general_motion_w_z,
#        joint_1_p, joint_2_p, joint_1_v, joint_2_v,
#        joint_1_f, joint_2_f]

# init_obs = [0.0, 1.2, 1.570796326794896, 
#             0.0, 0.0, 0.0, 
#             0.0, 0.0, 0.0, 0.0, 
#             0.0, 0.0]

    def reset(self, seed=None):
        """ Resets the environment to an initial state.

        Args:
            seed (int, optional): random seed. Defaults to None.

        Returns:
            obs (np.array): observation of the initial state
            info (dict): auxiliary diagnostic information. Defaults to {}. 
        """
        self.time_step = 0
        self.epi_reward = 0
        obs = np.array(self.rws.sendCmd(cmd(reset=1), success_callback))\
            .astype(np.float32)  # reset sire
        obs[2] = adjust_angle(obs[2])
        obs[10:12] = [0, 0]

        return obs, {}

    def cal_reward(self, obs, action):
        """ Calculates reward according to observation and action information.

        Args:
            obs (np.array): observation provided by step method
            action (np.array): action that updates state

        Returns:
            reward (double): reward as a result of taking action
        """
        rpy_penalty = - 0.1 * (obs[2] - 1.5708)**2    
        height_penalty = - 0.5 * (obs[1] - 1.2)**2 
        torque_penalty =  - 0.05 * (action[0]**2 + action[1]**2)
        reward = rpy_penalty + height_penalty + torque_penalty + self.step_reward
         
        return reward

    def cal_isdone(self, obs):
        """ Calculates whether end state has been reached.

        Args:
            obs (np.array): observation information provided by step method

        Returns:
            isdone (bool): whether agent reaches terminal state 
        """
        isdone = False
        if (
            (abs(obs[0]) >= 0.6)                   # x offset check
            or (obs[1] <= 0.2)                     # y height check
            # or (abs(obs[2] - 1.5708) >= 1.5708)  # rpy check
            or (self.time_step >= self.step_max)   # max step check
        ):   
            isdone = True
            print('epi_step:', self.time_step, '  epi_reward:', self.epi_reward)

        return isdone    
    
    def step(self, action):
        """ Runs one timestep of environment's dynamics using agent actions.

        Args:
            action (np.array): action provided by agent to update environment state

        Returns:
            obs (np.array): next observation due to agent action
            reward (float): reward as a result of taking action
            isdone (bool): whether agent reaches terminal state 
            truncated (bool): truncation information. Defaults to False.
            info (dict): auxiliary diagnostic information. Defaults to {}. 
        """
        self.time_step += 1
        action_ = self.torque * action  # real torque
        obs = np.array(self.rws.sendCmd(cmd(action_, self.frame_skip, 0), success_callback)).astype(np.float32)  # simu with sire
        # TODO: add last action to the observation list:
        # can significantly improve the efficiency of training
        # WHY?
        obs[2] = adjust_angle(obs[2])
        obs[10:12] = action[0:2]
        reward = self.cal_reward(obs, action)
        self.epi_reward += reward
        isdone = self.cal_isdone(obs)   

        return obs, reward, isdone, False, {}
        
    def render(self):   
        """ Implements render function.
        """
        # wb.open('localhost:8001')

    def close(self):  
        """ Closes reinforcement learning environment.
        """
        self.websocket.close()  # close connection with sire
