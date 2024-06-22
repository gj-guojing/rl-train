# import
import numpy as np
import torch as th
from algos import TD3, SAC

class ActorMLP(th.nn.Module):
    """ Inherits torch.nn.Module to define an actor multilayer perceptron.

    Args:
        torch (obj): PyTorch class
    """
    def __init__(self, observation_space_dim, net_dim):
        """ Inits structure of ActorMLP.

        Args:
            observation_space_dim (int): dimension of observation space
            net_dim (int): dimension of net layers
        """
        super(ActorMLP, self).__init__()
        self.fc1 = th.nn.Linear(observation_space_dim, net_dim[0])
        self.relu1 = th.nn.ReLU()
        self.fc2 = th.nn.Linear(net_dim[0], net_dim[1])
        self.relu2 = th.nn.ReLU()
        self.fc3 = th.nn.Linear(net_dim[1], 2)
        self.tanh = th.nn.Tanh()

    def forward(self, x):
        """ Implements forward propagation of ActorMLP.

        Args:
            x (np.array): input of ActorMLP

        Returns:
            x (np.array): output of ActorMLP
        """
        x = th.from_numpy(x).float()  # numpy to torch tensor
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        x = self.tanh(x)
        x = x.detach().numpy()  # torch tensor to numpy

        return x

class Policy():
    """ Implements function of policy net.
    """
    def __init__(self, trained_actor, observation_space_dim, net_dim):
        """ Inits parameters of policy net.

        Args:
            trained_actor (net): trained net loaded by torch
            observation_space_dim (int): dimension of observation space
            net_dim (int): dimension of net layers
        """
        # assign parameters of loaded net to state dict
        self.state_dict = {}
        self.state_dict['fc1.weight'] = trained_actor['state_dict']['mu.0.weight']
        self.state_dict['fc1.bias'] = trained_actor['state_dict']['mu.0.bias']
        self.state_dict['fc2.weight'] = trained_actor['state_dict']['mu.2.weight']
        self.state_dict['fc2.bias'] = trained_actor['state_dict']['mu.2.bias']
        self.state_dict['fc3.weight'] = trained_actor['state_dict']['mu.4.weight']
        self.state_dict['fc3.bias'] = trained_actor['state_dict']['mu.4.bias']
        # define my actor net
        self.my_actor = ActorMLP(observation_space_dim, net_dim)
        self.my_actor.load_state_dict(self.state_dict)  # assign parameters of state dict into my actor net

    def state_to_action(self, state):
        """ Calculates action of state according to policy net.

        Args:
            state (np.array): state provided by step method

        Returns:
            action (np.array): action provided by actor net
        """
        action = self.my_actor.forward(state)        # forward propagation
        action = np.clip(action, a_min=-1, a_max=1)  # limit output in range of [-1, 1]

        return action

class OnnxableSAC(th.nn.Module):
    def __init__(self, actor: th.nn.Module):
        super().__init__()
        self.actor = actor
    def forward(self, observation: th.Tensor) -> th.Tensor:
        return self.actor(observation, deterministic=True)
    
class OnnxableTD3(th.nn.Module):
    def __init__(self, actor: th.nn.Module):
        super().__init__()
        self.actor = actor
    def forward(self, observation: th.Tensor) -> th.Tensor:
        return self.actor(observation)

def get_onnxable_model(model, algo):
    """ Transfers sb3 model to onnxable model.

    Args:
        model (obj): sb3 model
        algo (str): reinforcement learning algorithm

    Returns:
        OnnxableModel: onnxable model
    """
    if algo == "SAC":
        return OnnxableSAC(model.policy.actor)
    elif algo == "TD3":
        return OnnxableTD3(model.policy.actor)

def model_to_traced_actor(task_name, algo):
    """ Transfers saved model to traced actor.

    Args:
        algo (str): reinforcement learning algorithm
        task_name (str): name of task (model)
    """
    if algo == "SAC":
        model = SAC.load('./saves/model/' + task_name, device="cpu")
    elif algo == "TD3":
        model = TD3.load('./saves/model/' + task_name, device="cpu")
  
    # transfer model to traced module
    onnxable_model = get_onnxable_model(model, algo)
    observation_size = model.observation_space.shape
    dummy_input = th.randn(1, *observation_size)
    traced_module = th.jit.trace(onnxable_model.eval(), dummy_input)
    frozen_module = th.jit.freeze(traced_module)
    frozen_module = th.jit.optimize_for_inference(frozen_module)

    # save traced model
    th.jit.save(frozen_module, './saves/traced_actor/' + task_name + '_traced.pt')

    # print(model.actor)
    dummy_input = th.randn(1, *observation_size)
    loaded_module = th.jit.load('./saves/traced_actor/' + task_name + '_traced.pt')
    print("test output: ", loaded_module(dummy_input))
    print("transfer model to traced actor successfully!")

def save_model(model, task_name, algo):
    """ Saves model after training.

    Args:
        model (obj): trained model generated by reinforcement learning algorithm
        algo (str): reinforcement learning algorithm
        task_name (str): name of task (model)
    """  
    print("training complete, start saving......")
    # save model and actor net
    model.save('./saves/model/' + task_name + '.pkl')
    model.save('./saves/model/' + task_name)
    model.actor.save('./saves/actor/'+ task_name + '.pt')

    # ````````````old implement````````````(not stable)
    # # save jit.trace model to be loaded by c++
    # example = th.randn(1, observation_space_dim)  # set example of trace
    # traced_actor = th.jit.trace(model.actor, example)
    # traced_actor.save('./saves/actor/'+ task_name + '_traced.pt')

    # ````````````new implement````````````
    # transfer model to traced actor
    model_to_traced_actor(task_name, algo)
    
    # save last task name
    with open('./saves/task_name.txt', 'a') as f:
        f.write(task_name)
        f.write('\n')

if __name__ == "__main__":
    model_to_traced_actor(task_name="062114_biped", algo="SAC")