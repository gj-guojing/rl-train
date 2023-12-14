# import
from stable_baselines3 import TD3, PPO
import argparse

from SireGymEnv import SireGymEnv
from TargetGymEnv import TargetGymEnv
from utils.rl_utils import *
from eval import *

def main(args):

    # define env
    if args.task == 'balance':
        env = SireGymEnv()
        env.make(frame_skip=args.frame_skip)
    elif args.task == 'target':
        env = TargetGymEnv()
        env.make(frame_skip=args.frame_skip, target=[0, 1.1])

    # 评估模式
    if args.iseval:
        eval(env, args.task_name, args.net_dim)

    # 训练模式
    else:     

        if args.isload:
            # load model
            model = TD3.load('./model/' + args.task_name + '.pkl', env)  
            
            model.learn(total_timesteps=args.step_num)
            save_model(model, env.observation_space_dim, args.task_name + '_load')                                  

        else:
            # define model
            model = TD3(
                "MlpPolicy", 
                env=env,
                policy_kwargs={"net_arch" : args.net_dim},
                verbose=1,
                tensorboard_log='./logs',
                device=args.device
            )

            model.learn(total_timesteps=args.step_num)
            save_model(model, env.observation_space_dim, args.task_name)


if __name__ == '__main__':

    # 解析命令行参数
    parser = argparse.ArgumentParser()

    parser.add_argument('--iseval', type=bool, default=False, help='evaluating mode')
    parser.add_argument('--isload', type=bool, default=False, help='train with trained model')
    
    parser.add_argument('--task', type=str, default='balance', help='training task')
    parser.add_argument('--task_name', type=str, help='task name')
    parser.add_argument('--device', type=str, default='cpu', help='training device')
    parser.add_argument('--step_num', type=int, default=200000, help='total number of steps of training')
    parser.add_argument('--frame_skip', type=int, default=25, help='step length of training')
    parser.add_argument('--net_dim', nargs='+', type=int, default=[64, 64], help='dimension of network')
    
    args = parser.parse_args()

    main(args)