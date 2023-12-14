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
    websocket.connect("ws://127.0.0.1:5868")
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

# 12.11：安装gpu版本的pytorch
def gpu_torch_test():

    import torch   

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

if __name__ == "__main__":

    # cmd_test()
    # random_action_test()
    # check_my_env()
    gpu_torch_test()