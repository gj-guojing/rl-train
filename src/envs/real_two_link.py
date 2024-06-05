# import
import gymnasium as gym
import websocket as ws
import numpy as np
from utils.cmd import RobotSocket, cmd_two_link, success_callback_12_link

class RealTwoLinkEnv(gym.Env):
    """ Inherits gym environment class.
    Implements basic functions of real reinforcement learning environment.

    Args:
        gym (obj): standard API for reinforcement learning
    """    
    def __init__(self, render_mode=None):
        """ Inits parameters of RealOneLinkEnv.

        Args:
            render_mode (str, optional): mode of render. Defaults to None.
        """
        # dims    
        self.action_space_dim = 2
        self.observation_space_dim = 4

        # spaces
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(self.action_space_dim, ), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.observation_space_dim, ), dtype=np.float32)  
        # time
        self.total_time = 5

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
        # set initial position
        self.init = init

# obs = [jp, jv, jf]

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
        # randomize initial position
        self._position = [np.random.uniform(-np.pi/2, np.pi/2), np.random.uniform(-np.pi/2, np.pi/2)] if self.init is None else self.init
        # 1 deg = 0.017 rad // 0.01 rad = 0.57 deg

        obs_list = np.array(self.rws.sendCmd(cmd_two_link(step=self.frame_skip, reset=2, position=self._position), success_callback_12_link)).astype(np.float32)  # reset sire
        # re-organize order of obs
        obs = [*obs_list, 0, 0] if self.observation_space_dim == 6 else obs_list
        state = np.array(obs).astype(np.float32)
        print('init_pos: ', self._position)

        return state, {}

    def cal_reward(self, obs, action):
        """ Calculates reward according to observation and action information.

        Args:
            obs (np.array): observation provided by step method
            action (np.array): action that updates state

        Returns:
            reward (double): reward as a result of taking action
        """
        r_p = np.exp(- 5 * max((obs[0] - 0)**2, (obs[1] - 0)**2))
        r_v = np.exp(- 1 * max((obs[2] - 0)**2, (obs[3] - 0)**2))
        torque = 1 - max(action[0]**2, action[1]**2)
        reward = 0.6 * r_p + 0.2 * r_v + 0.2 * torque
        # print(reward)
         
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
            (abs(obs[0] - 0) >= np.pi/2) or
            (abs(obs[1] - 0) >= np.pi/2) or
            (self.time_step >= self.step_max)
        ):
            isdone = True
            print('epi_step:', self.time_step, ', epi_reward:', self.epi_reward, '\n')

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
        _action = self.MAX_TORQUE * action  # real torque
        msg = np.array(self.rws.sendCmd(cmd_two_link(_action, self.frame_skip), success_callback_12_link)).astype(np.float32)  # simu with sire
        # TODO: add last action to the observation list:
        # can significantly improve the efficiency of training
        # WHY?
        state = np.array([*msg, *action]).astype(np.float32) if self.observation_space_dim == 6 else np.array(msg).astype(np.float32)
        reward = self.cal_reward(state, action)
        self.epi_reward += reward
        isdone = self.cal_isdone(state)   

        return state, reward, isdone, False, {}
        
    def render(self):   
        """ Implements render function.
        """
        # wb.open('localhost:8001')

    def close(self):  
        """ Closes reinforcement learning environment.
        """
        self.websocket.close()  # close connection with sire
