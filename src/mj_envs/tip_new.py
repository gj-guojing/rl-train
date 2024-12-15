#import
from mj_envs.tip import *

class TipNewEnv(TipEnv):
    def __init__(self):
        #* open mujoco viewer directly:
        #* $ python -m mujoco.viewer --mjcf=./mj_envs/model/tip_1203.xml
        super().__init__()
        self.cmd_func = cmd_3a
        self.callback = success_callback_3a
        self.xml_path = "./mj_envs/model/tip_1203.xml"
        self.mf = friction()

    def make(self, frame_skip=25, render_mode=False, sim=None):
        super().make(frame_skip, render_mode, sim)

    def mj_get_state(self):
        obs = super().mj_get_state()
        return obs
    
    def mj_set_state(self, state):
        super().mj_set_state(state)
    
    def mj_exfrc(self, exfrc, t_start, t_end):
        super().mj_exfrc(exfrc, t_start, t_end)

    def mj_rdexf(self, exf_max):
        super().mj_rdexf(exf_max)

    def reset(self, seed=None):
        obs, _ = super().reset(seed)
        return obs, {}
    
    def cal_reward(self, obs, action):
        reward = super().cal_reward(obs, action)
        return reward
    
    def cal_isdone(self, obs):
        isdone = super().cal_isdone(obs)
        return isdone
    
    def multi_mj_step(self, action, step): 
        super().multi_mj_step(action, step)

    def step(self, action):
        print()
        self.time_step += 1

        if self.control_type == 'T':
            _action = self.MAX_TORQUE * action
        elif self.control_type == 'P':
            # print('nn output: ', action)
            _action = clamp(pd_controller(action, self.last_obs[1:3], self.last_obs[4:6], 10, 1.5), self.MAX_TORQUE)
            # print('pd output: ', _action)

        frc = self.mf.cal_friction(v=self.last_obs[3:6], a=self.last_acc)
        trq_frc = [0, *_action] - frc
        print("action =", [0, *_action], "-->", trq_frc)
        
        if self.sim == "mujoco":
            # add external force
            # self.mj_exfrc(exfrc=-4, t_start=5, t_end=5.1)
            # self.mj_exfrc(exfrc=-5, t_start=8, t_end=8.1)
            # self.mj_rdexf(exf_max=3)
            # print("qfrc", self.data.qfrc_applied)
            # print("xfrc", self.data.xfrc_applied) 

            # multi-step
            self.multi_mj_step([0, *_action], self.frame_skip)
            # get observation
            obs = self.mj_get_state()
        elif self.sim == "sire":
            # add friction
            obs = np.array(self.rws.sendCmd(self.cmd_func(action=trq_frc, 
                                                          step=self.frame_skip), 
                                            self.callback)[0:6]).astype(np.float32)  # simu with sire
            # obs[0] -= np.pi/2

        # sensor noise
        if self.is_noise:
            noise_q = np.random.uniform(-self.noise_scale_q, self.noise_scale_q, 3)
            noise_v = np.random.uniform(-self.noise_scale_v, self.noise_scale_v, 3)
            noise = [*noise_q, *noise_v]
            print("add noise =", noise)
            obs += noise

        reward = self.cal_reward(obs, _action)
        self.epi_reward += reward

        # buffer
        self.last_acc = (obs[3:6] - self.last_obs[3:6]) / self.dt
        print("acc =", self.last_acc)
        self.last_action = _action
        self.last_obs = obs

        # render the simulation
        if self.render_mode and self.sim == "mujoco":
            self.viewer.sync()

        isdone = self.cal_isdone(obs)
        
        return obs, reward, isdone, False, {}

    def render(self):
        super().render()
    
    def close(self):
        super().close()
