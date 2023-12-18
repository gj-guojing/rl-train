# import
from envs.base import BaseEnv
from envs.target import TargetEnv
from envs.target_com import TargetComEnv
from envs.traj import TrajectoryEnv

def env_registry(task, frame_skip=25, target=[0.2, 1]):
    """ Registers reinforcement learning environment.

    Args:
        task (str): task name of reinforcement learning environment
        frame_skip (int, optional): length of a time step. Defaults to 25. 
        target (list, optional): given target of end. Defaults to None.

    Returns:
    env (obj): registered environment
    """
    if task == 'balance':
        env = BaseEnv()
        env.make(frame_skip=frame_skip)
    elif task == 'target':
        env = TargetEnv()
        env.make(frame_skip=frame_skip, target=target)
    elif task == 'target_com':
        env = TargetComEnv()
        env.make(frame_skip=frame_skip, target=target)   
    elif task == 'traj':
        env = TrajectoryEnv()
        env.make(frame_skip=frame_skip, target=target)
    else:
        print('Invalid task')
    return env