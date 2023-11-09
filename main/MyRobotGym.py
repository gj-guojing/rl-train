# import
import matlab.engine
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class MyRobotGym(gym.Env):

    def __init__(self, render_mode=None):

        self.eng = matlab.engine.start_matlab()
        self.env_name = None

        # spaces
        self.action_space = spaces.Box(low=-1, high=1, shape=(2, ), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(11, ), dtype=np.float32)  # 怎么设置无边界？
        # self.action_space_dim = None
        # self.observation_space_dim = None
            
        # time
        self.sample_time = 0.025  # Ts
        self.final_time = 5       # Tf
        self.pause_time = None
        self.max_step = int(self.final_time / self.sample_time)

        pass


    def make(self, name):

        self.env_name = name
        self.eng.robotParametersRL(nargout=0)
        self.eng.load_system(self.env_name, nargout=0) 
        self.eng.set_param(self.env_name, 'StopTime', str(self.final_time), nargout=0)  # 设定总仿真时间 
        
        return None
    

    def reset(self, seed=None):
        
        # 先结束上个episode的仿真
        self.eng.set_param(self.env_name, 'SimulationCommand', 'stop', nargout=0)

        # 初始化pause_time和控制信号
        self.pause_time = self.sample_time
        self.eng.set_param(self.env_name + '/pause_time', 'value', str(self.pause_time), nargout=0)  
        self.eng.set_param(self.env_name + '/action', 'value', str([0, 0]), nargout=0)  
        
        # 设置仿真状态为暂停
        self.eng.set_param(self.env_name, 'SimulationCommand', 'start', nargout=0)  # 开始仿真
        self.eng.set_param(self.env_name, 'SimulationCommand', 'pause', nargout=0)  # 暂停仿真

        state = np.array(self.eng.eval('out.observation.Data')[-1]).astype(np.float32)

        return state, {}
    
    
    def step(self, action):

        # 此时仿真状态还是paused，把action、pause_time写入再设为continue，实现时序控制
        self.eng.set_param(self.env_name + '/action', 'value', str(action), nargout=0)               # 更新控制信号
        self.eng.set_param(self.env_name + '/pause_time', 'value', str(self.pause_time), nargout=0)  # 更新pause_time
        self.eng.set_param(self.env_name, 'SimulationCommand', 'continue', nargout=0)

        # 获取仿真状态（running/paused/stop)
        model_status = self.eng.get_param(self.env_name, 'SimulationStatus')
        
        while model_status == 'running':
            continue

        # 和matlab工作区交互数据：s_, r, d
        state_ = np.array(self.eng.eval('out.observation.Data'))[-1].astype(np.float32)
        reward = np.array(self.eng.eval('out.reward.Data'))[-1].astype(float)[0]
        isdone = np.array(self.eng.eval('out.isdone.Data'))[-1].astype(bool)[0]
        time = np.array(self.eng.eval('out.time.Data'))[-1].astype(np.float32)[0]

        # print('\ntime: ' + str(time) + 
        #       ', action: ', str(action) + 
        #       ', reward: ' + str(reward) + 
        #       ', isdone: ' + str(isdone) +
        #       '\nobservation: ', str(state_))

        self.pause_time += self.sample_time  # 把pause_time每次都加上Ts     
        if self.pause_time > self.final_time:
            isdone = True                                              
            
        return state_, reward, bool(isdone), False, {}
        

    def render(self):   

        return None
        

    def close(self):  # 没被sb3调用，待检测

        self.eng.set_param(self.env_name, 'SimulationCommand', 'stop', nargout=0)
        
        return None
    

    def exit(self):       

        self.eng.quit()

        return None