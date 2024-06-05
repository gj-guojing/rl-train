# import
from algos import TD3, PPO, SAC
import argparse
from utils.registry import *
from utils.net import save_model
from eval import eval

def main(args):

    TARGET = [0, 0.725]
    # registry env
    env = env_registry(args.task, frame_skip=args.fs, target=TARGET)
    task_name = datetime.now().strftime('%m%d%H') + '_' + args.task + '_[' + str(TARGET[0]) + ',' + str(TARGET[1]) + ']' if args.task == '' else args.name
    save_json(args, task_name)  # save args as json

    # evaluation mode
    if args.eval:
        eval(env, args.eval).eval()

    # training mode
    else:
        # define rl model
        ALGORITHMS = {
                "TD3": TD3, "td3": TD3,
                "SAC": SAC, "sac": SAC,
                "PPO": PPO, "ppo": PPO,
            }
        if args.load:
            load_path = './saves/model/' + args.load + '.pkl'
            # load trained model
            model = ALGORITHMS[args.algo].load(
                load_path, env
            )                                               
        else:
            # define rl model
            model = ALGORITHMS[args.algo](
                "MlpPolicy", 
                env=env,
                policy_kwargs={"net_arch": args.net},
                verbose=1,
                tensorboard_log='./logs',
                device=args.device,
                stats_window_size=args.window_size,
            )
        # train and save
        model.learn(total_timesteps=args.step, log_interval=args.log_interval)
        save_model(model, task_name, args.algo)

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
    parser.add_argument('--window_size', type=int, default=100, help='window size for the rollout logging')
    parser.add_argument('--log_interval', type=int, default=4, help='interval of logging information')
    args = parser.parse_args()
    main(args)