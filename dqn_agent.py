from dataclasses import dataclass
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
# torch for tensor computations
# nn for neural network modules
# optim for optimization algorithms

# Creates a neural network with an input dimension, hidden layers, and an output dimension.
# in this case:
# 6 input neurons
# 64 hidden neurons
# 64 hidden neurons
# 3 output neurons
# Linear: connects every input neuron to every output neuron of the next layer.
# ReLU (Rectified Linear Unit) = max(0, x): introduces non-linearity, allowing the network to learn complex patterns.
# nn.Sequential: executes all layers consecutively
#   Input → Linear → ReLU → Linear → ReLU → Linear → Output
def make_mlp(input_dim: int, hidden_nn_layers, output_dim: int) -> nn.Module:
    layers = []
    in_features = input_dim
    for out_features in hidden_nn_layers:
        layers += [nn.Linear(in_features, out_features), nn.ReLU()]
        in_features = out_features
    layers += [nn.Linear(in_features, output_dim)]
    return nn.Sequential(*layers)

# Creates two DQN agents (DQN = Deep Q-Network)
# Builds a Q-network (Q_net) and an identical target network (target_net) and copies the weights
#   from net into target_net (DQN stabilization trick)
# in this case both agents share the same networks, so they do not learn independently
def build_agents(config, env) -> tuple:
    Q_net = make_mlp(env.obs_dim, config["model"]["hidden_nn_layers"], env.action_space_n)
    target_net = make_mlp(env.obs_dim, config["model"]["hidden_nn_layers"], env.action_space_n)
    target_net.load_state_dict(Q_net.state_dict())
    
    agent_r = DQNAgent(Q_net, target_net, env.action_space_n,
                        gamma=config["agent"]["gamma"],
                        lr=config["agent"]["lr"],
                        target_update_interval=config["agent"]["target_update_interval"],
                        device=config["run"]["device"])
    
    agent_l = DQNAgent(Q_net, target_net, env.action_space_n,
                        gamma=config["agent"]["gamma"],
                        lr=config["agent"]["lr"],
                        target_update_interval=config["agent"]["target_update_interval"],
                        device=config["run"]["device"])
    return agent_r, agent_l

# container for one experience 
# nn.Modules expect torch.Tensors as input
@dataclass
class Batch:    
    s: torch.Tensor     # state
    a: torch.Tensor     # action
    r: torch.Tensor     # reward
    s2: torch.Tensor    # next state (s')
    d: torch.Tensor     # done flag

# FIFO-buffer for (s,a,r,s',done)
# np.zeros to declare fixed-size arrays filled with zeros
class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)      # s
        self.actions = np.zeros((capacity,), dtype=np.int64)            # a
        self.rewards = np.zeros((capacity,), dtype=np.float32)          # r
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32) # s'
        self.dones = np.zeros((capacity,), dtype=np.float32)            # done
        self.idx = 0    # next index to insert
        self.size = 0   # current size of the buffer

    # adds a new experience to the buffer, overwriting the oldest if full
    def add(self, s, a, r, s2, d):
        i = self.idx % self.capacity
        self.obs[i] = s
        self.actions[i] = a
        self.rewards[i] = r
        self.next_obs[i] = s2
        self.dones[i] = float(d)
        self.idx += 1
        self.size = min(self.size + 1, self.capacity)

    # create a random batch of experiences for training
    # radom for uncorrelatedness
    def sample(self, batch_size: int) -> Batch:
        idxs = np.random.randint(0, self.size, size=batch_size)
        return Batch(
            s=torch.from_numpy(self.obs[idxs]),
            a=torch.from_numpy(self.actions[idxs]),
            r=torch.from_numpy(self.rewards[idxs]),
            s2=torch.from_numpy(self.next_obs[idxs]),
            d=torch.from_numpy(self.dones[idxs]),
        )

# Deep Q-Network Agent
class DQNAgent:
    def __init__(self, net: nn.Module, target_net: nn.Module, n_actions: int,
                 gamma: float, lr: float, target_update_interval: int, device):
        self.net = net
        self.target_net = target_net
        self.n_actions = n_actions
        self.gamma = gamma
        self.target_update_interval = target_update_interval
        self.device = device
        self.net.to(device); self.target_net.to(device)
        self.optim = optim.Adam(self.net.parameters(), lr=lr)   # Adaptive Moment Estimation optimizer: Gradient descent algorithm for more efficient training
        self.loss_fn = nn.MSELoss() # Mean Squared Error loss function: measures error between predicted and target Q-values; the smaller the error, the better the prediction
        self._updates = 0

    # action based on epsilon-greedy policy
    # with probability epsilon: random action (exploration)
    # with probability 1-epsilon: action with highest Q-value (exploitation)
    def act(self, obs, epsilon: float) -> int:
        if np.random.rand() < epsilon:
            return np.random.randint(self.n_actions)
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(obs, dtype=np.float32)).to(self.device) # input/state for the network
            q = self.net(x.unsqueeze(0))    # output/q-value for the actions, unsqueeze(0) adds a batch dimension, because the network expects batches
            return int(q.argmax(dim=1).item())  # returns the index of the action with the highest Q-value

    # updates the Q-network based on a batch of experiences
    def update(self, batch: Batch) -> float:
        # Move batch data (states, actions, rewards, next states, done flags) to the device
        s = batch.s.to(self.device)
        a = batch.a.to(self.device)
        r = batch.r.to(self.device)
        s2 = batch.s2.to(self.device)
        d = batch.d.to(self.device)

        # Compute predicted Q-values for the taken actions Q(s,a)
        q = self.net(s).gather(1, a.view(-1,1)).squeeze(1)

        # Compute target Q-values using the target network (no gradients)
        # target = r + (1 - d) * gamma * max_a' Q_target(s2, a')
        with torch.no_grad():
            q_next = self.target_net(s2).max(1)[0]
            target = r + (1.0 - d) * self.gamma * q_next

        # Compute loss between predicted Q and target Q
        loss = self.loss_fn(q, target)

        # Backpropagation: clear old gradients, compute new gradients, update weights
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()

        # Count updates and sync target network every target_update_interval steps
        self._updates += 1
        if self._updates % self.target_update_interval == 0:
            self.sync_target()

        # Return loss value as float (useful for logging)
        return float(loss.item())
    
    # copies the weights from the Q-network to the target network
    def sync_target(self):
        self.target_net.load_state_dict(self.net.state_dict())
