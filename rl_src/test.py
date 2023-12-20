# import
import websocket as ws
import numpy as np
from stable_baselines3.common.env_checker import check_env 
import torch

from envs.base import BaseEnv
from envs.target_com import TargetComEnv
from envs.traj import TrajectoryEnv

from utils.cmd import *
from utils.plan import Trajectory
from utils.registry import *

def cmd_test():
    """ 11.21: Tests websocket to communicate with sire and modifies success_callback method.
    """
    websocket = ws.WebSocket()
    websocket.connect("ws://127.0.0.1:5868")
    rws = RobotSocket(websocket)
    a = [1,1]
    s = 25

    for i in range(10):
        obs = rws.sendCmd(cmd(a, s), success_callback)
    websocket.close()

def random_action_test():
    """ 11.23: Completes BalanceEnv framework and set up a random action test.
    """
    env = BaseEnv()
    env.make(frame_skip=25)
    reward_ep = 0
    
    for episode in range(10):
        print('reset!')
        init_state, _ = env.reset()
        print(init_state)
        for step in range(env.step_max):
            action = (2 * np.random.rand(1,2) - np.array([1, 1]))[0]  # random action
            # action = [0,0]
            obs, reward, isdone, truncated, info = env.step(action)
            print(env.time_step, obs, reward, isdone)
            reward_ep += reward
            if isdone:  # check isdone
                print('episode ends, reward_ep = ', reward_ep)
                break

def check_my_env():
    """ 11.24: Uses check_env method of sb3 to check gym environment.
    """
    env = TargetComEnv()
    env.make(target=[0.2, 1])
    check_env(env) 

def gpu_torch_test():
    """ 12.11: Installs gpu version of pytorch.
    """
    print(torch.__version__)
    # '1.8.0'   
    print(torch.cuda.is_available())  
    # True   
    print(torch.cuda.device(0))   
    # <torch.cuda.device object at 0x0000014CCCDD4788>
    print(torch.cuda.device_count()) 
    # 1
    print(torch.cuda.get_device_name(0))
    # 'GeForce GTX 1650'  

def test_traj_env():
    """ 12.18: Tests TrajectoryEnv
    """
    trajenv = TrajectoryEnv(stable_time=3)
    trajenv.make(target=[0.2,1])
    trajenv.reset()

    isdone = False
    while not isdone:
        action = [0, 0]
        state, reward, isdone, truncated, info = trajenv.step(action)

if __name__ == "__main__":
    # cmd_test()
    # random_action_test()
    # check_my_env()
    # gpu_torch_test()
    test_traj_env()