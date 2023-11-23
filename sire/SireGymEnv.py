# import
import gymnasium as gym
from gymnasium import spaces
from utils.utils import *
from utils.send_command import RobotSocket
import websocket as ws
import numpy as np

class SireGymEnv(gym.Env):

    def __init__(self, render_mode=None):

        # spaces        
        self.action_space_dim = 2
        self.observation_space_dim = 12
        self.action_space = spaces.Box(low=-1, high=1, shape=(2, ), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(12, ), dtype=np.float32)  

        # time
        # self.step_time = 0.025  
        # self.total_time = 5     
        # self.max_step = int(self.total_time / self.step_time)

        pass

    def make(self, frame_skip):
        
        self.frame_skip = frame_skip
        self.websocket = ws.WebSocket()
        self.websocket.connect("ws://127.0.0.1:5867")
        self.rws = RobotSocket(self.websocket)

        return None
    
    def reset(self, seed=None):

        state_ = self.rws.sendCmd(cmd([0, 0], self.frame_skip, reset=1), success_callback)

        return state_, {}
    
    def step(self, action):

        state_ = self.rws.sendCmd(cmd(action, self.frame_skip, reset=0), success_callback)
        reward = get_reward(state_)
        isdone = get_isdone(state_)   

        return state_, reward, bool(isdone), False, {}
        
    def render(self):   

        return None  

    def close(self):  
        
        return None
    
    def exit(self):   

        self.websocket.close()

        return None