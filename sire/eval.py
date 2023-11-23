## test file with gym env

# import
from SireGymEnv import SireGymEnv
import numpy as np

if __name__ == "__main__":
    
    env = SireGymEnv()
    env.make(frame_skip=25)
    reward_ep = 0
    
    for episode in range(3):

        print('################################')
        print('##                            ##')
        print('##           reset!           ##')
        print('##                            ##')
        print('################################')

        state_, _ = env.reset()
        print(state_)
        for step in range(100):
            action = (2 * np.random.rand(1,2) - np.array([1, 1]))[0]  # random action
            # action = [0,0]
            state_, reward, isdone, truncated, info = env.step(action)
            print(state_)
            reward_ep += reward
            if isdone:  # check isdone
                env.close()
                break