# import
import matlab.engine
from MyRobotGym import MyRobotGym
import numpy as np
from stable_baselines3.common.env_checker import check_env 
from stable_baselines3 import TD3, PPO
import torch


# python调用matlab初始化
def matlab_init():
    
    # matlab启动
    eng = matlab.engine.start_matlab() 
    # eng.desktop(nargout=0)  # 启动matlab窗口
    eng.eval('clear;clc;',nargout=0)
    eng.robotParametersRL(nargout=0)  # simulink中的参数脚本


# 随机设置action进行仿真
def random_action():

    matlab_init()  # matlab初始化
    # 定义环境
    env = MyRobotGym()
    env.make('myRobotNoAgent')
    max_episode = 2  # 训练轮数

    # 主循环
    print('simulation starts!')
    for ep in range(max_episode):
        env.reset()
        print('\n=============================== ep:', ep + 1, '==============================')
        reward_ep = 0  
        for step in range(env.max_step):
            # action = choose_action()
            action = (2 * np.random.rand(1,2) - np.array([1, 1]))[0]  # 随机设置action
            state_, reward, isdone, truncated, info = env.step(action)
            reward_ep += reward
            if isdone:  # 判断单轮仿真是否结束
                env.close()
                break
    # env.exit()


# 用sb3内置的check_env()函数检查自定义gym环境是否有bug
# 如果没有其它输出，则自定义gym环境没有bug
def check_my_env():

    matlab_init()  # matlab初始化   
    # 定义环境
    env = MyRobotGym()
    env.make('myRobotNoAgent')
    check_env(env)  # sb3函数
    

# 用于部署actor网络
class ActorMLP(torch.nn.Module):

    def __init__(self, dim):

        super(ActorMLP, self).__init__()
        self.fc1 = torch.nn.Linear(11, dim[0])
        self.relu1 = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(dim[0], dim[1])
        self.relu2 = torch.nn.ReLU()
        self.fc3 = torch.nn.Linear(dim[1], 2)
        self.tanh = torch.nn.Tanh()

    def forward(self, x):

        x = torch.from_numpy(x).float()  # numpy转torch tensor
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        x = self.tanh(x)
        x = x.detach().numpy()  # torch tensor转numpy

        return x


# 根据state计算policy网络输出action
def state_to_action(trained_actor, dim, state):

    # 赋值
    state_dict = {}
    state_dict['fc1.weight'] = trained_actor['state_dict']['mu.0.weight']
    state_dict['fc1.bias'] = trained_actor['state_dict']['mu.0.bias']
    state_dict['fc2.weight'] = trained_actor['state_dict']['mu.2.weight']
    state_dict['fc2.bias'] = trained_actor['state_dict']['mu.2.bias']
    state_dict['fc3.weight'] = trained_actor['state_dict']['mu.4.weight']
    state_dict['fc3.bias'] = trained_actor['state_dict']['mu.4.bias']

    # 部署actor网络
    my_actor = ActorMLP(dim)
    my_actor.load_state_dict(state_dict)            # 将trained_actor参数传到my_actor中
    action = my_actor.forward(state)                # 前向传播
    action = np.clip(action, a_min=-1, a_max=1)  # 把输出限制在[-1, 1]内

    return action


# 设置随机state测试state_to_action()函数
def random_state_test(task_name, dim):

    model = TD3.load('./model/' + task_name + '.pkl')
    actor = torch.load('./actor/' + task_name + '.pt') 
    # actor = torch.jit.load('./actor/task_1e6_traced.pt')

    for i in range(5):
        s = np.random.rand(11)
        model_a = model.predict(s)[0]        # sb3模型predict()函数
        mynet_a = state_to_action(actor, dim, s)  # 自定义actor网络前向传播

        print('s: ', s)
        print('model_a: ', model_a)
        print('mynet_a: ', mynet_a)
        print()


# 测试把训练好的模型转化为torch.jit.trace格式
def net_to_jit_trace(task_name):

    model = TD3.load('./model/' + task_name + '.pkl')
    model.actor.save('./actor/'+ task_name + '.pt')
    print(model.actor['state_dict'])
        
    # 保存jit.trace模型
    example = torch.randn(1, 11)  # 设置trace的example
    traced_actor = torch.jit.trace(model.actor, example)
    traced_actor.save('./actor/'+ task_name + '_traced.pt')


# main函数中保存模型
def save_model(model, task_name):
        
    # 保存模型和网络
    model.save('./model/' + task_name + '.pkl')
    model.actor.save('./actor/'+ task_name + '.pt')

    # 保存jit.trace模型
    example = torch.randn(1, 11)  # 设置trace的example
    traced_actor = torch.jit.trace(model.actor, example)
    traced_actor.save('./actor/'+ task_name + '_traced.pt')


def test():

    actor = torch.load('./actor/td3_2e5_1109.pt')


# 主函数
if __name__ == '__main__':

    # random_action()
    # check_my_env()
    # state_to_action()
    # random_state_test('td3_2e5_1109', [64,64])
    # net_to_jit_trace('task_td3_2e5')
    # test()
    print()