# import
from MyRobotGym import MyRobotGym
from utils import *

def eval(task_name, net_dim):

    matlab_init()
    
    # 定义环境
    env = MyRobotGym()
    env.make('myRobotNoAgent')
    state, info = env.reset()  # 初始状态
    isdone = False 
    score = 0

    # 加载训练好的模型
    trained_model = torch.load('./actor/' + task_name + '.pt')    

    # 测试
    while not isdone:
        # action, _ = trained_model.predict(observation=state)  # 模型predict()函数
        action = state_to_action(trained_model, net_dim, state)  # 自定义actor网络前向传播
        state, reward, isdone, truncated, info = env.step(action=action)
        score += reward
    env.close()
    print('score: ', score)

