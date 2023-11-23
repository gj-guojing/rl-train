# import
from SireGymEnv import SireGymEnv
from utils.utils import *
from stable_baselines3 import TD3, PPO
import argparse
from eval import *
from simulink.utils import save_model

def main(args):

    # 评估模式
    if args.eval:
        eval(args.task_name, args.net_dim)

    # 训练模式
    else:     
        # define env
        env = SireGymEnv()
        env.make('myRobotNoAgent')

        # define model
        model = TD3(
            "MlpPolicy", 
            env=env,
            policy_kwargs={"net_arch" : args.net_dim},
            verbose=1,
            tensorboard_log='./logs'
        )
        # model = PPO(
        #     "MlpPolicy", 
        #     env=env, 
        #     policy_kwargs={"net_arch" : [64, 64]},
        #     verbose=1,
        #     tensorboard_log="./logs"
        # )
        model.learn(total_timesteps=args.step_num)
        
        save_model(model, args.task_name)


if __name__ == '__main__':

    # 解析命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval', type=bool, default=False, help='evaluating mode')
    parser.add_argument('--task_name', type=str, help='task name of training')
    parser.add_argument('--step_num', type=int, default=100000, help='total number of steps of training')
    parser.add_argument('--net_dim', nargs='+', type=int, help='dimension of network')
    args = parser.parse_args()

    main(args)