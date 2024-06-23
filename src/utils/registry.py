# import
from envs import *
from mj_envs import *
from datetime import datetime
import json
from utils.log import *

def env_registry(task, frame_skip=25, target=[0.2, 1], init=None):
    """ Registers reinforcement learning environment.

    Args:
        task (str): task name of reinforcement learning environment
        frame_skip (int, optional): length of a time step. Defaults to 25. 
        target (list, optional): given target of end. Defaults to [0.2, 1].

    Returns:
    env (obj): registered environment
    """
    env_tar = {
        'target': TargetEnv,
        'traj': TrajectoryEnv,
        'real_target': RealTargetEnv,
    }
    env_no_tar = {
        'balance': BaseEnv,
        'real_tip': RealTIPEnv,
        'real_tip_random': RealTIPRandomEnv,
        'real_one_link': RealOneLinkEnv,
        'real_two_link': RealTwoLinkEnv,
    }
    env_mj = {
        "biped": BipedEnv,
        "mj_tip": MjTipEnv,
    }
    try:
        if task in env_tar:
            _env = env_tar[task]()
            _env.make(frame_skip=frame_skip, target=target, init=init)
        elif task in env_no_tar:
            _env = env_no_tar[task]()
            _env.make(frame_skip=frame_skip, init=init)
        elif task in env_mj:
            _env = env_mj[task]()
            _env.make(frame_skip=frame_skip, render_mode=True)
    except:
        # logging.error("invalid env")
        return

    return _env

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
