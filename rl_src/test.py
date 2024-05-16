# Only as test code, will not be called by other code of the project!
# import
import websocket as ws
import numpy as np
from stable_baselines3.common.env_checker import check_env 
import torch

from envs.base import BaseEnv
from envs.traj import TrajectoryEnv
from envs.real import RealEnv
from envs.real_target import RealTargetEnv

from utils.cmd import *
from utils.plan import Trajectory
from utils.registry import *
from utils.net import Policy
from utils.model import TIPModel

def cmd_test():
    """ 11.21: Tests websocket to communicate with sire and modifies success_callback method.
    """
    websocket = ws.WebSocket()
    websocket.connect("ws://127.0.0.1:5868")
    rws = RobotSocket(websocket)
    a = [1,1]
    s = 25

    for i in range(10):
        obs = rws.sendCmd(cmd(a, s), success_callback_new)
        # model = TIPModel()
        # print(model.forward_kinematics(*obs[0:3])[0:2])
        print(obs)
    websocket.close()

def random_action_test():
    """ 11.23: Completes BalanceEnv framework and set up a random action test.
    """
    env = RealTargetEnv()
    env.make(frame_skip=25)
    
    for episode in range(2):
        print('reset!')
        reward_ep = 0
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
    env = RealTargetEnv()
    env.make(target=[0.2, 0.7])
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

def test_net_time():
    """ 1225: Tests time of Policy forward.
    """
    # load trained model
    task_name = '1204_25f'
    trained_actor = torch.load('./saves/actor/' + task_name + '.pt')    
    policy = Policy(trained_actor, 12, [64, 64])
    time1 = time.time()
    for i in range(1000):
        state = np.random.rand(1,12)
        time11 = time.time()
        action = policy.state_to_action(state)
        time22 = time.time()
        print(state, action, time22-time11)
    time2 = time.time()
    print(time2 - time1)

def list_files_in_directory():
    """ 12.28: Saves txt.
    """
    import os   
    files = os.listdir('./saves/model')
    with open('./saves/task_name.txt', 'w') as f:
        for file_name in files:
            f.write(file_name + '\n')

def random_frame_skip():
    """ 03.18: Randomizes frame skip
    """
    fs_mean = 25
    fs_std = 1
    fs_list = []
    for i in range(10000):
        fs_list.append(np.around(np.random.normal(fs_mean, fs_std)))
    print({i: np.bincount(fs_list)[i] for i in range(0, len(np.bincount(fs_list)))})

import torch as th

class OnnxablePolicy(th.nn.Module):
    def __init__(self, actor: th.nn.Module):
        super().__init__()
        self.actor = actor

    def forward(self, observation: th.Tensor) -> th.Tensor:
        # NOTE: You may have to postprocess (unnormalize) actions
        # to the correct bounds (see commented code below)
        return self.actor(observation, deterministic=True)  # SAC
        return self.actor(observation)                      # TD3

def model_to_traced_actor(task_name):
    """ 05.16: Transforms saved model to traced actor
    """
    from stable_baselines3 import TD3, SAC
    actor = th.load('./saves/actor/' + task_name + '.pt')   
    model = SAC.load('./saves/model/' + task_name, device="cpu")
    # model = TD3.load('./saves/model/' + task_name, device="cpu")
    onnxable_model = OnnxablePolicy(model.policy.actor)

    observation_size = model.observation_space.shape
    dummy_input = th.randn(1, *observation_size)
    traced_module = th.jit.trace(onnxable_model.eval(), dummy_input)
    frozen_module = th.jit.freeze(traced_module)
    frozen_module = th.jit.optimize_for_inference(frozen_module)
    th.jit.save(frozen_module, './saves/traced_actor/' + task_name + '_traced.pt')
    # print(model.actor)
    dummy_input = th.randn(1, *observation_size)
    loaded_module = th.jit.load('./saves/traced_actor/' + task_name + '_traced.pt')
    print(loaded_module(dummy_input))

def eval_test():
    a = np.array([1,1,1,1,1,1,1,1,1,1,1,1,1,1]).reshape(1,-1)
    t = th.from_numpy(a).float()
    print(t)
    loaded_module = th.jit.load('./saves/traced_actor/0515_retrain_traced.pt')
    print(loaded_module(t))

if __name__ == "__main__":
    # model_to_traced_actor('0510_retrain')
    eval_test()