# import
import json

def cmd(action=[0, 0], step=25, reset=0):

    cmd = "sim_act -a={%f,%f} -s=%d -r=%f" % (action[0], action[1], step, reset)   

    return cmd

def success_callback(msg):

    # 解析json字符串
    data_dict = json.loads(msg.data.decode('utf-8'))
    # print(data_dict)

    # 解析字典
    general_motion_p = data_dict['general_motion_p'][0] 
    general_motion_v = data_dict['general_motion_v'][0]
    motors_p = data_dict['motors_p']
    motors_v = data_dict['motors_v']
    motors_f = data_dict['motors_a']

    # 合并列表
    obs_p = [general_motion_p[0], general_motion_p[1], general_motion_p[3]]
    obs_v = [general_motion_v[0], general_motion_v[1], general_motion_v[5]]
    obs_list = obs_p + obs_v + motors_p + motors_v + motors_f
    # print(obs_list)

    return obs_list

def get_reward(state):

    reward = 0

    return reward

def get_isdone(state):

    isdone = False

    return isdone

