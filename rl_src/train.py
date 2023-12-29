# import
from stable_baselines3 import TD3, PPO
import argparse
from eval import *

def main(args):
    # registry env
    env = env_registry(args.task, frame_skip=args.frame_skip, target=[0.2,0.7])

    # evaluation mode
    if args.iseval:
        eval(env, args.task_name, args.net_dim)

    # training mode
    else:     
        if args.isload:
            # load rl model from saves
            model = TD3.load('./saves/model/' + args.task_name + '.pkl', env)        
            model.learn(total_timesteps=args.step_num)
            save_model(model, env.observation_space_dim, args.task_name + '_load')     
            save_json(args)                             
        else:
            # define rl model
            model = TD3(
                "MlpPolicy", 
                env=env,
                policy_kwargs={"net_arch" : args.net_dim},
                verbose=1,
                tensorboard_log='./logs',
                device=args.device
            )
            model.learn(total_timesteps=args.step_num)

            # autoset name of model and actor
            _task_name = datetime.now().strftime('%m%d') + '_' + args.task + '_[' + str(env.target[0]) + ',' + str(env.target[1]) + ']'
            save_model(model, env.observation_space_dim, _task_name)
            save_json(args)

if __name__ == '__main__':
    # parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--iseval', type=bool, default=False, help='evaluating trained model')
    parser.add_argument('--isload', type=bool, default=False, help='training with trained model')
    parser.add_argument('--task', type=str, default='traj', help='training task')
    parser.add_argument('--task_name', type=str, help='task name')
    parser.add_argument('--device', type=str, default='cpu', help='training device')
    parser.add_argument('--step_num', type=int, default=2000000, help='total number of training steps')
    parser.add_argument('--frame_skip', type=int, default=25, help='step length of training')
    parser.add_argument('--net_dim', nargs='+', type=int, default=[64, 64], help='network dimension')    
    args = parser.parse_args()
    main(args)