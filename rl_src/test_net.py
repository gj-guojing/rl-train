from utils.net import *
from utils.registry import *
from utils.model import *
import time

# load trained model
task_name = '1204_25f'
trained_actor = torch.load('./saves/actor/' + task_name + '.pt')    
policy = Policy(trained_actor, 12, [64, 64])

time1 = time.time()
for i in range(1000):
    state = np.random.rand(1,12)
    time11 = time.time()
    action = policy.state_to_action(state)
    time22 = time.time()
    print(state, action, time22-time11)
time2 = time.time()

print(time2 - time1)