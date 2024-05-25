# import
from stable_baselines3 import TD3, PPO, SAC
import argparse
from eval import *

def main(args):
    # registry env
    _target = [0,0.725]
    env = env_registry(args.task, frame_skip=args.fs, target=_target)
    if args.name == '':
        _task_name = datetime.now().strftime('%m%d%H') + '_' + args.task + '_[' + str(_target[0]) + ',' + str(_target[1]) + ']' 
    else:
        _task_name = args.name
    save_json(args, _task_name)

    # evaluation mode
    if args.eval != '':
        eval(env, args.eval)

    # training mode
    else:    
        if args.load != '':
            # load rl model from saves
            if args.algo == "TD3":
                model = TD3.load('./saves/model/' + args.load + '.pkl', env)
            elif args.algo == "SAC":
                model = SAC.load('./saves/model/' + args.load + '.pkl', env)        
            model.learn(total_timesteps=args.step)
            #save
            print("training complete, start saving......")
            save_model(model, _task_name, args.algo)                                                      
        else:
            # define rl model
            if args.algo == "TD3":
                model = TD3(
                    "MlpPolicy", 
                    env=env,
                    policy_kwargs={"net_arch" : args.net},
                    verbose=1,
                    tensorboard_log='./logs',
                    device=args.device
                    # stats_window_size=100,
                    # learning_rate=args.lr
                )
            elif args.algo == "SAC":
                model = SAC(
                    "MlpPolicy", 
                    env=env,
                    policy_kwargs={"net_arch" : args.net},
                    verbose=1,
                    tensorboard_log='./logs',
                    # device=args.device
                    # stats_window_size=100,
                    # learning_rate=args.lr
                )
            model.learn(total_timesteps=args.step)
            # save
            print("training complete, start saving......")
            save_model(model, _task_name, args.algo)

if __name__ == '__main__':
    # parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval', type=str, default='', help='name of evaluating model')
    parser.add_argument('--load', type=str, default='', help='name of loaded model')
    parser.add_argument('--name', type=str, default='', help='name of task name')
    parser.add_argument('--task', type=str, default='real_tip_random', help='training task')
    parser.add_argument('--device', type=str, default='cpu', help='training device')
    parser.add_argument('--step', type=int, default=1000000, help='total number of training steps')
    parser.add_argument('--fs', type=int, default=25, help='step length (ms) of training')
    parser.add_argument('--net', nargs='+', type=int, default=[256, 256], help='network dimension')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')    
    parser.add_argument('--algo', type=str, default='SAC', help='reinforcement learning algorithm')
    parser.add_argument('--info', type=str, help='information about training')
    args = parser.parse_args()
    main(args)