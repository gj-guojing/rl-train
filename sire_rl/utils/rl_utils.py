# import
import numpy as np
import torch
 
# 用于部署actor网络
class ActorMLP(torch.nn.Module):

    def __init__(self, observation_space_dim, net_dim):

        super(ActorMLP, self).__init__()
        self.fc1 = torch.nn.Linear(observation_space_dim, net_dim[0])
        self.relu1 = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(net_dim[0], net_dim[1])
        self.relu2 = torch.nn.ReLU()
        self.fc3 = torch.nn.Linear(net_dim[1], 2)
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
class Policy:

    def __init__(self, trained_actor, observation_space_dim, net_dim):
        # 赋值
        self.state_dict = {}
        self.state_dict['fc1.weight'] = trained_actor['state_dict']['mu.0.weight']
        self.state_dict['fc1.bias'] = trained_actor['state_dict']['mu.0.bias']
        self.state_dict['fc2.weight'] = trained_actor['state_dict']['mu.2.weight']
        self.state_dict['fc2.bias'] = trained_actor['state_dict']['mu.2.bias']
        self.state_dict['fc3.weight'] = trained_actor['state_dict']['mu.4.weight']
        self.state_dict['fc3.bias'] = trained_actor['state_dict']['mu.4.bias']
        # 部署actor网络
        self.my_actor = ActorMLP(observation_space_dim, net_dim)
        self.my_actor.load_state_dict(self.state_dict)  # 将trained_actor参数传到my_actor中

    def state_to_action(self, state):
        
        action = self.my_actor.forward(state)        # 前向传播
        action = np.clip(action, a_min=-1, a_max=1)  # 把输出限制在[-1, 1]内

        return action

# main函数中保存模型
def save_model(model, observation_space_dim, task_name):
        
    # 保存模型和网络
    model.save('./model/' + task_name + '.pkl')
    model.actor.save('./actor/'+ task_name + '.pt')

    # 保存jit.trace模型
    example = torch.randn(1, observation_space_dim)  # 设置trace的example
    traced_actor = torch.jit.trace(model.actor, example)
    traced_actor.save('./actor/'+ task_name + '_traced.pt')
