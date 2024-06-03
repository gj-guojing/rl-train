# import
from algos import TD3, PPO, SAC
import argparse
from eval import *

def main(args):
    # registry env
    TARGET = [0,0.725]
    env = env_registry(args.task, frame_skip=args.fs, target=TARGET)
    if args.name == '':
        TASK_NAME = datetime.now().strftime('%m%d%H') + '_' + args.task + '_[' + str(TARGET[0]) + ',' + str(TARGET[1]) + ']' 
    else:
        TASK_NAME = args.name
    save_json(args, TASK_NAME)

    # evaluation mode
    if args.eval != '':
        eval(env, args.eval)

    # training mode
    else:    
        if args.load != '':
            # load rl model from saves
            LOAD_PATH = './saves/model/' + args.load + '.pkl'
            if args.algo == "TD3" or args.algo == "td3":
                model = TD3.load(LOAD_PATH, env)
            elif args.algo == "SAC" or args.algo == "sac":
                model = SAC.load(LOAD_PATH, env)        
            elif args.algo == "PPO" or args.algo == "ppo":
                model = PPO.load(LOAD_PATH, env)
            # train
            model.learn(total_timesteps=args.step)
            # save
            save_model(model, TASK_NAME, args.algo)                                                      
        else:
            # define rl model
            if args.algo == "TD3" or args.algo == "td3":
                model = TD3(
                    "MlpPolicy", 
                    env=env,
                    policy_kwargs={"net_arch": args.net},
                    verbose=1,
                    tensorboard_log='./logs',
                    device=args.device,
                    stats_window_size=100,
                )
            elif args.algo == "SAC" or args.algo == "sac":
                model = SAC(
                    "MlpPolicy", 
                    env=env,
                    policy_kwargs={"net_arch": args.net},
                    verbose=1,
                    tensorboard_log='./logs',
                    device=args.device,
                    stats_window_size=100,
                )
            elif args.algo == "PPO" or args.algo == "ppo":
                model = PPO(
                    "MlpPolicy", 
                    env=env,
                    policy_kwargs={"net_arch": args.net},
                    verbose=1,
                    tensorboard_log='./logs',
                    device=args.device,
                    stats_window_size=100,
                )
            # train
            model.learn(total_timesteps=args.step, log_interval=4)
            # save
            save_model(model, TASK_NAME, args.algo)

if __name__ == '__main__':
    # parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval', type=str, default='', help='name of evaluating model')
    parser.add_argument('--load', type=str, default='', help='name of loaded model')
    parser.add_argument('--name', type=str, default='', help='name of training task')
    parser.add_argument('--task', type=str, default='real_tip_random', help='training task')
    parser.add_argument('--device', type=str, default='cpu', help='training device')
    parser.add_argument('--step', type=int, default=1000000, help='total steps of training task')
    parser.add_argument('--fs', type=int, default=25, help='step length (ms) of training task')
    parser.add_argument('--net', nargs='+', type=int, default=[256, 256], help='network dimension')
    # parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')    
    parser.add_argument('--algo', type=str, default='SAC', help='reinforcement learning algorithm')
    parser.add_argument('--info', type=str, help='information about training')
    args = parser.parse_args()
    main(args)