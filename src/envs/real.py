# import
import gymnasium as gym
import websocket as ws
import numpy as np
from utils.cmd import RobotSocket, cmd, success_callback_new

class RealEnv(gym.Env):
    """ Inherits gym environment class.
    Implements basic functions of real reinforcement learning environment.

    Args:
        gym (obj): standard API for reinforcement learning
    """    
    def __init__(self, render_mode=None):
        """ Inits parameters of RealEnv.

        Args:
            render_mode (str, optional): mode of render. Defaults to None.
        """
        # dims    
        self.action_space_dim = 2
        self.observation_space_dim = 14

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
        self.step_max = int(1000 * self.total_time / frame_skip)
        self.step_reward = 1  # to be modified
        # set max torque
        self.MAX_TORQUE = 10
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

# action = [motion1, motion2]

# obs = [j0p, j1p, j2p, j0v, j1v, j2v, j1f, j2f]

    def reset(self, seed=None):
        """ Resets the environment to an initial state.

        Args:
            seed (int, optional): random seed. Defaults to None.

        Returns:
            obs_ (np.array): modified state of the initial state
            info (dict): auxiliary diagnostic information. Defaults to {}. 
        """
        self.time_step = 0
        self.epi_reward = 0
        obs_list = np.array(self.rws.sendCmd(cmd(step=self.frame_skip, reset=1), success_callback_new)).astype(np.float32)  # reset sire
        # re-organize order of obs
        obs = [*obs_list, 0, 0]

        return obs, {}

    def cal_reward(self, obs, action):
        """ Calculates reward according to observation and action information.

        Args:
            obs (np.array): observation provided by step method
            action (np.array): action that updates state

        Returns:
            reward (double): reward as a result of taking action
        """
        reward = self.step_reward
         
        return reward

    def cal_isdone(self, obs):
        """ Calculates whether end state has been reached.

        Args:
            obs (np.array): observation information provided by step method

        Returns:
            isdone (bool): whether agent reaches terminal state 
        """
        isdone = False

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
        obs_list = np.array(self.rws.sendCmd(cmd(action_, self.frame_skip, 0), success_callback_new)).astype(np.float32)  # simu with sire
        # TODO: add last action to the observation list:
        # can significantly improve the efficiency of training
        # WHY?
        obs = [*obs_list, *action]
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
