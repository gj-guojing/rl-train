# import
import websocket as ws
import numpy as np
from stable_baselines3.common.env_checker import check_env 
import torch

from SireGymEnv import SireGymEnv
from utils.cmd_utils import *

# 11.21：测试用websocket与sire通信，修改了success_callback函数
def cmd_test():

    websocket = ws.WebSocket()
    websocket.connect("ws://127.0.0.1:5867")
    rws = RobotSocket(websocket)
    a = [1,1]
    s = 25

    for i in range(10):
        obs = rws.sendCmd(cmd(a, s), success_callback)
    websocket.close()


# 11.23：完成SireGymEnv框架，设置随机action测试
def random_action_test():
    
    env = SireGymEnv()
    env.make(frame_skip=25)
    reward_ep = 0
    
    for episode in range(10):

        print('########################')
        print('##                    ##')
        print('##       reset!       ##')
        print('##                    ##')
        print('########################')

        init_state, _ = env.reset()
        print(init_state)
        for step in range(env.step_max):
            action = (2 * np.random.rand(1,2) - np.array([1, 1]))[0]  # random action
            # action = [0,0]
            obs, reward, isdone, truncated, info = env.step(action)
            print(env.step_num, obs, reward, isdone)
            reward_ep += reward
            if isdone:  # check isdone
                print('episode ends, reward_ep = ', reward_ep)
                break

# 11.24：使用sb3的check_env函数检测gym环境
def check_my_env():
    
    env = SireGymEnv()
    env.make()
    check_env(env)

def load_net():
    task_name = '1128_td3_2e5_25f'
    net_dim = [128, 128]
    trained_actor = torch.load('./actor/' + task_name + '.pt')    


if __name__ == "__main__":

    # cmd_test()
    # random_action_test()
    # check_my_env()
    load_net()