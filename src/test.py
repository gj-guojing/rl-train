# Only as test code, will not be called by other code of the project!
# import
import websocket as ws
import numpy as np
from algos.common.env_checker import check_env 
import torch    
import matplotlib.pyplot as plt
import os
import pandas as pd

from envs import *
from mj_envs import *
from utils.cmd import *
from utils.plan import Trajectory
from utils.registry import *
from utils.net import Policy
from utils.model import TIPModel
from utils.controller import PID, pd_controller, clamp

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
    env = BipedEnv()
    env.make(render_mode=True)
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
    """ 03.18: Randomizes frame skip.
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
        # return self.actor(observation)                      # TD3

def model_to_traced_actor(task_name):
    """ 05.16: Transforms saved model to traced actor.
    """
    from algos import TD3, SAC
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
    """ 05.24: Tests policy forward. 
    """
    s = np.array([1,1,1,1,1,1,1,1,1,1,1,1,1,1]).reshape(1,-1)
    t = th.from_numpy(s).float()
    print(t)
    loaded_module = th.jit.load('./saves/traced_actor/0515_retrain_traced.pt')
    print(loaded_module(t))

def test_mj_tip():
    env = MjTipEnv()
    env.make(frame_skip=25, render_mode=True)
    isdone = False
    for epi in range(50):
        print('epi:', epi)
        obs = env.reset()
        while not isdone:
            time.sleep(0.025)
            # action = np.random.random(2)
            action = np.zeros(2)
            obs, reward, isdone, truncated, _ = env.step(action)
        isdone = False
    env.close()

def compare_sire_and_mujoco():
    """ 06.17: Compares SIRE and MuJoCo.
    # """
    fs = 1
    env = TipEnv()
    env.make(frame_skip=fs, render_mode=False, sim="sire")
    env_ = TipEnv()
    env_.make(frame_skip=fs, render_mode=False, sim="mujoco")

    env.reset()
    env_.reset()

    for i in range(100):
        print(f"step: {i}")

        action = np.array([0.2, 0.2])

        print("sire:")
        env.step(action)

        print("mujoco:")
        env_.step(action)

        print()

    isdone = False
    env.close()

def delete_saves(file):
    """ Deletes saved files.

    Args:
        file (str): file name
    """
    try:
        os.remove("./saves/actor/" + file + ".pt")
        os.remove("./saves/traced_actor/" + file + "_traced.pt")
        os.remove("./saves/model/" + file + ".pkl")
        os.remove("./saves/model/" + file + ".zip")
    except:
        print("not exist")
    try:
        os.remove("./saves/epi/" + file + ".csv")
        os.remove("./saves/epi/" + file + ".png")
    except:
        print("not exist")
    print("deleted:", file)

def utpr_pd_test():
    import mujoco
    model = mujoco.MjModel.from_xml_path("./mj_envs/model/tip_1203.xml")
    data = mujoco.MjData(model)
    viewer = mujoco.viewer.launch_passive(model, data)   

    init = np.array([-0.5])
    pos_target = np.array([0])  
    vel_target = np.array([1])
    data.qpos = init
    
    q_pos_list = []
    q_vel_list = []
    t_list = []
    t = 0

    vel_controller = PID(kp=10, ki=0, kd=0)
    pos_controller = PID(kp=0, ki=0, kd=0)
    
    while t < 10:
        t += 0.001
        t_list.append(t)
        # 获取当前关节位置和速度
        qpos = data.qpos[:3]  # 前3个关节
        qvel = data.qvel[:3]
        q_pos_list.append(np.copy(qpos))
        q_vel_list.append(np.copy(qvel))

        # 计算控制力矩
        # vel_target = pos_controller.calculate(pos_target, qpos)
        output = vel_controller.calculate(vel_target, qvel)
        print(output)

        data.ctrl[:] = output
        mujoco.mj_step(model, data)

        viewer.sync()

        if np.allclose(qpos, pos_target, atol=1e-1):
            print("目标位置已达到")

    q_pos_list = np.array(q_pos_list)
    q_vel_list = np.array(q_vel_list)
    plt.figure()
    plt.subplot(211)    
    plt.plot(t_list, q_pos_list[:,0], linewidth=2)
    plt.legend(['qpos'])
    plt.xlabel('time (s)')
    plt.ylabel('joint angle (rad)')   
    plt.subplot(212)    
    plt.plot(t_list, q_vel_list[:,0], linewidth=2)
    plt.legend(['qvel'])
    plt.xlabel('time (s)')
    plt.ylabel('joint velocity (rad)')
    plt.show()

def test_policy_output(model_name):
    policy = th.jit.load('./saves/traced_actor/' + model_name + '.pt')
    state = np.array([-0.709584,	-0.799892,	-0.310185,	0.0340769,	0.00588668,	-0.0118602, 4.62429,	0.16038,	
                      -0.709297,	-0.799833,	-0.310175,	0.0153218,	0.00428877,	0.00508506, 4.73388,	0.0206269	])
    target = policy(th.from_numpy(state.reshape(1,-1))).numpy()[0]
    torque = clamp(pd_controller(target,
                                 state[9:11], 
                                 state[12:14],
                                 20,
                                 1), 
                                 10)
    print(torque)
    # data = pd.read_csv('./employ/mvbaltap_2024-12-17--13-59-46.txt', delimiter='\t')
    # n = 0
    # for i in range(50):
    #     state = np.array([data['q1'][i], data['q2'][i], data['q3'][i], data['qd1'][i], data['qd2'][i], data['qd3'][i]])
    #     action = policy(th.from_numpy(state.reshape(1,-1))).numpy()[0]
    #     if np.isclose(action * 10, np.array([data['t2_cmd'][i], data['t3_cmd'][i]]), atol=1e-3).all():
    #         n += 1
    #     print(i, n)
    #     print(action * 10, np.array([data['t2_cmd'][i], data['t3_cmd'][i]]))

if __name__ == "__main__":
    # delete_saves('122620_tip_new')
    test_policy_output('122620_tip_new_traced')
