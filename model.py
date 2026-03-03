import torch
from torch import nn
import torch.nn.functional as F

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim ,hid_dim=256, is_dual_dqn_enabled=True):
        super(DQN, self).__init__()
        self.is_dual_dqn_enabled = is_dual_dqn_enabled
        self.fc1 = nn.Linear(state_dim, hid_dim)
        # self.fc2 = nn.Linear(128, 128)
        # self.fc3 = nn.Linear(128, action_dim)
        if is_dual_dqn_enabled:
            ## we need to calculate the value and advantage separately
            self.fc2_advantage = nn.Linear(hid_dim, hid_dim)
            self.fc3_advantage = nn.Linear(hid_dim, action_dim)

            self.fc2_value = nn.Linear(hid_dim, hid_dim)
            self.fc3_value = nn.Linear(hid_dim, 1)
        else:
            self.fc2 = nn.Linear(hid_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        if self.is_dual_dqn_enabled:
            advantage = F.relu(self.fc2_advantage(x))
            advantage_f = self.fc3_advantage(advantage)

            value = F.relu(self.fc2_value(x))
            valuef = self.fc3_value(value)
            return valuef + advantage_f - torch.mean(advantage_f, dim=1, keepdim=True)
        else:
            return self.fc2(x)

if __name__ == '__main__':
    state_dim = 12
    action_dim = 2
    net = DQN(state_dim, action_dim)
    state = torch.randn(10, state_dim)
    output = net(state)
    print(output)