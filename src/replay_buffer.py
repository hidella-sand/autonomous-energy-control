"""Store and sample past interactions for DQN training."""

import random
from collections import deque

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity):
        # When the buffer is full, the oldest experience is removed.
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, terminated):
        # Copy the states so saved experiences cannot change later.
        self.buffer.append((state.copy(), action, reward,
                            next_state.copy(), terminated))

    def sample(self, batch_size, device):
        # Pick random experiences instead of using consecutive steps.
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, terminated = zip(*batch)

        # Convert the batch into tensors that PyTorch can use.
        states = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        next_states = torch.as_tensor(np.asarray(next_states), dtype=torch.float32, device=device)
        terminated = torch.as_tensor(terminated, dtype=torch.bool, device=device)

        return states, actions, rewards, next_states, terminated

    def __len__(self):
        return len(self.buffer)
