# import
from envs import *
from datetime import datetime
import json

def env_registry(task, frame_skip=25, target=[0.2, 1]):
    """ Registers reinforcement learning environment.

    Args:
        task (str): task name of reinforcement learning environment
        frame_skip (int, optional): length of a time step. Defaults to 25. 
        target (list, optional): given target of end. Defaults to [0.2, 1].

    Returns:
    env (obj): registered environment
    """
    if task == 'balance':
        env = BaseEnv()
        env.make(frame_skip=frame_skip)
    elif task == 'target':
        env = TargetEnv()
        env.make(frame_skip=frame_skip, target=target)
    elif task == 'traj':
        env = TrajectoryEnv()
        env.make(frame_skip=frame_skip, target=target)
    elif task == 'real_target':
        env = RealTargetEnv()
        env.make(frame_skip=frame_skip, target=target)
    elif task == 'real_tip':
        env = RealTIPEnv()
        env.make(frame_skip=frame_skip)
    elif task == 'real_tip_random':
        env = RealTIPRandomEnv()
        env.make(frame_skip=frame_skip)
    elif task == 'real_one_link':
        env = RealOneLinkEnv()
        env.make(frame_skip=frame_skip)
    elif task == 'real_two_link':
        env = RealTwoLinkEnv()
        env.make(frame_skip=frame_skip)
    else:
        print('Invalid task')
    return env

def save_json(args, task_name):
    """ Saves all information of Env and RL.

    Args:
        args (Namespace): input arguments
    """
    info_dict = {}
    info_dict['time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    info_dict.update(vars(args))
    info_dict['name'] = task_name
    if args.task == 'real_tip_random':
        info_dict['weight'] = RealTIPRandomEnv().WEIGHT.tolist()
    info_json = json.dumps(info_dict, indent=4)
    print(info_json)
         
    with open('./saves/task_history.json', 'rb+') as f:
        try:
            # delete last character
            f.seek(-1,2)
            f.truncate()
            # write
            with open('./saves/task_history.json', 'a') as f:
                f.write(',\n' + info_json + ']')
        except:
            # new write
            with open('./saves/task_history.json', 'a') as f:
                f.write('[' + info_json + ']')
