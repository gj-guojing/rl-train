#import
from mj_envs.tip import *

class TipNewEnv(TipEnv):
    def __init__(self):
        #* open mujoco viewer directly:
        #* $ python -m mujoco.viewer --mjcf=./mj_envs/model/tip_1203.xml
        super().__init__()
        self.cmd_func = cmd_3a
        self.callback = success_callback_3a
        self.xml_path = "./mj_envs/model/tip_ms.xml"
        self.mf = friction()
        # dims and spaces
        self.action_space_dim = 2
        self.observation_space_dim = 6
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(self.action_space_dim, ), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.observation_space_dim, ), dtype=np.float32)

        self.TOTAL_TIME = 10
        self.filter_length = 1

    def make(self, frame_skip=25, render_mode=False, sim=None, ct='T'):
        super().make(frame_skip, render_mode, sim, ct)

    def mj_get_state(self):
        qpos = self.data.qpos
        qvel = self.data.qvel
        qacc = self.data.qacc
        qfrc = self.data.actuator_force
        # end = self.tip_model.forward_kinematics(*qpos)
        # print(end)
        # endv = self.tip_model.forward_kinematics_vel(qpos, qvel)
        result = np.concatenate([qpos, qvel, qacc]).astype(np.float32)
        # print(result)
        return result
    
    def mj_set_state(self, state):
        super().mj_set_state(state)
    
    def mj_exfrc(self, exfrc, t_start, t_end):
        super().mj_exfrc(exfrc, t_start, t_end)

    def mj_rdexf(self, exf_max):
        super().mj_rdexf(exf_max)

    def reset(self, seed=None):
        obs, _ = super().reset(seed)
        # self.state_buffer = np.array([*self.last_obs, *self.last_action])
        # _state = np.array([*[0] * 8, *self.state_buffer])
        # self._res = np.array([0] * 9)
        # self.action_buffer = [np.array([0, 0])] * 10
        self._res = np.array([0] * 9)
        self.action_buffer = [np.array([0, 0])] * 20
        self.state_buffer = [np.array([0, 0, 0, 0, 0, 0])] * 20
        # print(obs)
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
        self.time_step += 1

        if self.control_type == 'T':

            _action = self.MAX_TORQUE * action

            # torque filter
            # self.action_buffer.append(_action)
            # _action = np.mean(self.action_buffer[-self.filter_length:], axis = 0)
            # _action = 0.2 * self.action_buffer[-2] + 0.8 * self.action_buffer[-1]
        
            if self.sim == "mujoco":
                # # add external force
                # self.mj_exfrc(exfrc=-7, t_start=5, t_end=5.1)
                # self.mj_exfrc(exfrc=-5, t_start=8, t_end=8.1)
                # self.mj_rdexf(exf_max=3)
                # print("qfrc", self.data.qfrc_applied)
                # print("xfrc", self.data.xfrc_applied) 

                # multi-step
                # _frc = clamp(self.mf.cal_friction(v=self._res[3:6], a=self._res[6:9]), 0)
                self.multi_mj_step([0, *_action], self.frame_skip)
                # get observation
                result = self.mj_get_state()
                self._res = result
            elif self.sim == "sire":
                # result = self.multi_sire_step_t_control(_action)
                result = self.single_sire_step_t_control(_action)
        elif self.control_type == "P":
            result, _action = self.multi_sire_step_p_control(action)

        obs = result[0:6]
        # state filter
        # self.state_buffer.append(obs)
        # print("state_sim::", obs)
        # obs = np.mean(self.state_buffer[-self.filter_length:], axis = 0)
        # obs = 0.2 * self.state_buffer[-2] + 0.8 * self.state_buffer[-1]
        # print("state_filter:", obs)

        acc = result[6:9]
        # sensor noise
        if self.is_noise:
            # noise_q = np.random.uniform(-self.noise_scale_q, self.noise_scale_q, 3)
            # noise_v = np.random.uniform(-self.noise_scale_v, self.noise_scale_v, 3)            
            noise_q = np.random.normal(0, self.noise_scale_q, 3)
            noise_v = np.random.normal(0, self.noise_scale_v, 3)
            noise = [*noise_q, *noise_v]
            print("with noise =", noise)
            obs += noise

        reward = self.cal_reward(obs, _action)
        self.epi_reward += reward

        # buffer
        self.last_acc = acc
        self.last_action = _action
        self.last_obs = obs
        # print(_state)
        # render the simulation
        if self.render_mode and self.sim == "mujoco":
            self.viewer.sync()

        isdone = self.cal_isdone(obs)
        
        return obs, reward, isdone, False, {}

    def render(self):
        super().render()
    
    def close(self):
        super().close()

    def multi_sire_step_p_control(self, target):
        # print(target, self._res[1:3])
        for i in range(self.frame_skip):
            _action = clamp(pd_controller(target,
                                          self._res[1:3], 
                                          self._res[4:6], 
                                          10, 
                                          1), self.MAX_TORQUE)
            # if self.time_step > 200 and self.time_step < 210:
            #     _action = [0, -1]

            # output torque filter
            # self.action_buffer.append(_action)
            # _action = np.mean(self.action_buffer[-2:], axis = 0)
            
            # _frc = clamp(self.mf.cal_friction(v=self._res[3:6], a=self._res[6:9]), self.MAX_TORQUE)
            # _trq_frc = [0, *_action] - _frc
            _trq_frc = [0, *_action]
            self._res = np.array(self.rws.sendCmd(self.cmd_func(action=_trq_frc, 
                                                  step=1,
                                                  delay=0), 
                                                  # delay=0), 
                                 self.callback)[0:9]).astype(np.float32)  # simu with sire
            # sensor noise
            if self.is_noise:
                noise_q = np.random.uniform(-self.noise_scale_q, self.noise_scale_q, 3)
                noise_v = np.random.uniform(-self.noise_scale_v, self.noise_scale_v, 3)
                noise = [*noise_q, *noise_v, 0, 0, 0]
                # print("add noise =", noise)
                self._res += noise
            # print(self._res, _action)
        return self._res, _action

    def multi_sire_step_t_control(self, _action):
        # # print(target, self._res[1:3])
        for i in range(self.frame_skip):
            _frc = clamp(self.mf.cal_f23riction(v=self._res[3:6], a=self._res[6:9]), np.random.uniform(0, 2))
            # _trq_frc = [0, *_action] - _frc 

            # random trq
            _trq_frc = [0, *_action] - _frc
            
            # _delay = np.random.uniform(0, 5) if self.stage == 3 else 0
            self._res = np.array(self.rws.sendCmd(self.cmd_func(action=_trq_frc, 
                                                  step=1,
                                                #   delay=_delay), 
                                                  delay=0), 
                                 self.callback)[0:9]).astype(np.float32)  # simu with sire
        # sensor noise
        # if self.is_noise:
        #     noise_q = np.random.uniform(-self.noise_scale_q, self.noise_scale_q, 3)
        #     noise_v = np.random.uniform(-self.noise_scale_v, self.noise_scale_v, 3)
        #     noise = [*noise_q, *noise_v, 0, 0, 0]
        #     # print("add noise =", noise)
        #     self._res += noise
        return self._res
    
    def single_sire_step_t_control(self, _action):
        _frc = clamp(self.mf.cal_friction(v=self._res[3:6], a=self._res[6:9]), np.random.uniform(0, 1))
        _trq_frc = [0, *_action]
        # _trq_frc = [0, *_action]
        # _delay = np.random.uniform(0, 5)
        _delay = 0
        # print(_delay)
        self._res = np.array(self.rws.sendCmd(self.cmd_func(action=_trq_frc, 
                                                step=self.frame_skip,
                                            #   delay=_delay), 
                                                delay=_delay), 
                                self.callback)[0:9]).astype(np.float32)  # simu with sire
        return self._res
