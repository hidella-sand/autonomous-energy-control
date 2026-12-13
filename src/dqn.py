"""Small Deep Q-Network for the MountainCar environment."""

import torch
from torch import nn

from .config import STATE_DIM, ACTION_DIM, HIDDEN_DIM


class DQN(nn.Module):
    """Predict one Q-value for each of the three possible actions."""

    def __init__(self):
        super().__init__()

        # Put position and velocity on similar scales before learning.
        # These fixed values come from the MountainCar observation limits.
        self.register_buffer("state_center", torch.tensor([-0.3, 0.0]))
        self.register_buffer("state_scale", torch.tensor([0.9, 0.07]))

        # Two small hidden layers are enough for this two-input problem.
        self.network = nn.Sequential(
            nn.Linear(STATE_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, ACTION_DIM),
        )

    def forward(self, state):
        # Works with one state or a batch of states.
        state = (state - self.state_center) / self.state_scale

        # Return raw Q-values, not probabilities. No softmax is needed.
        return self.network(state)
