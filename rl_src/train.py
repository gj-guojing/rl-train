# import
from stable_baselines3 import TD3, PPO
import argparse
from eval import *

def main(args):
    # registry env
    env = env_registry(args.task, frame_skip=args.frame_skip, target=[0.2, 0.7])
    if args.task_name == '':
        _task_name = datetime.now().strftime('%m%d%H') + '_' + args.task + '_[' + str(env.target[0]) + ',' + str(env.target[1]) + ']' 
    else:
        _task_name = args.task_name
    save_json(args, _task_name)

    # evaluation mode
    if args.iseval:
        eval(env, args.task_name, args.net_dim)

    # training mode
    else:    
        if args.isload:
            # load rl model from saves
            model = TD3.load('./saves/model/' + args.task_name + '.pkl', env)        
            model.learn(total_timesteps=args.step_num)
            save_model(model, env.observation_space_dim, args.task_name + '_retrain')                           
        else:
            # define rl model
            model = TD3(
                "MlpPolicy", 
                env=env,
                policy_kwargs={"net_arch" : args.net_dim},
                verbose=1,
                tensorboard_log='./logs',
                stats_window_size=100,
                device=args.device,
                learning_rate=args.lr
            )
            model.learn(total_timesteps=args.step_num)
            save_model(model, env.observation_space_dim, _task_name)

if __name__ == '__main__':
    # parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=str, default='', help='task name')
    parser.add_argument('--eval', type=bool, default=False, help='evaluating trained model')
    parser.add_argument('--load', type=bool, default=False, help='training with trained model')
    parser.add_argument('--task', type=str, default='traj', help='training task')
    parser.add_argument('--device', type=str, default='cpu', help='training device')
    parser.add_argument('--step', type=int, default=1000000, help='total number of training steps')
    parser.add_argument('--fs', type=int, default=25, help='step length (ms) of training')
    parser.add_argument('--net', nargs='+', type=int, default=[64, 64], help='network dimension')
    parser.add_argument('--lr', type=int, default=1e-3, help='learning rate')    
    args = parser.parse_args()
    main(args)