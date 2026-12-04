"""Baldwinian NEAT: fixed predictor + gradient-updated memory nodes.

    delta_hat = W @ m          # W frozen
    m <- m - lr * dL/dm        # only m is updated
    controller sees [x, m]
"""

from __future__ import annotations

import numpy as np
import torch

from neat.neat import NEAT, exists


class PredictiveCodingMemory:
    """Gradient-updated memory nodes paired with a fixed linear predictor."""

    def __init__(
        self,
        dim: int,
        pop_size: int,
        num_memory: int = 4,
        *,
        lr: float = 0.05,
        ttt: bool = True,
        seed: int | None = None
    ):
        assert dim > 0 and pop_size > 0 and num_memory > 0

        self.dim = dim
        self.pop_size = pop_size
        self.num_memory = num_memory
        self.lr = lr
        self.ttt = ttt

        generator = torch.Generator()
        if exists(seed):
            generator.manual_seed(seed)

        self.weights = torch.randn(dim, num_memory, generator = generator) / (num_memory ** 0.5)
        self.memory = torch.zeros(pop_size, num_memory)

    @property
    def state_dim(self) -> int:
        return self.dim + self.num_memory

    def reset(self):
        self.memory.zero_()

    def set_ttt(self, enabled: bool):
        self.ttt = bool(enabled)

    def observe(self, obs, indices = None):
        memory = self.memory[indices] if exists(indices) else self.memory

        if not torch.is_tensor(obs):
            obs_np = np.asarray(obs, dtype = np.float32)
            mem_np = memory.numpy()
            if obs_np.ndim == 1 and mem_np.ndim == 2:
                mem_np = mem_np[0]
            return np.concatenate((obs_np, mem_np), axis = -1)

        obs_t = obs.to(dtype = torch.float32)
        if obs_t.ndim == 1 and memory.ndim == 2:
            memory = memory[0]
        return torch.cat((obs_t, memory.to(device = obs_t.device)), dim = -1)

    @torch.no_grad()
    def update(self, obs, next_obs, dones = None, indices = None) -> float | None:
        if not self.ttt or self.lr <= 0.0:
            return None

        device = self.weights.device
        obs_t = torch.as_tensor(obs, dtype = torch.float32, device = device)
        next_obs_t = torch.as_tensor(next_obs, dtype = torch.float32, device = device)

        single = obs_t.ndim == 1
        if single:
            obs_t, next_obs_t = obs_t[None], next_obs_t[None]

        if exists(indices):
            memory = self.memory[indices]
        elif single and self.pop_size > 1:
            indices = [0]
            memory = self.memory[indices]
        else:
            memory = self.memory

        if exists(dones):
            valid = ~torch.as_tensor(dones, device = device).bool()
            if valid.ndim == 0:
                valid = valid[None]
        else:
            valid = torch.ones(len(obs_t), dtype = torch.bool, device = device)

        if not valid.any():
            return None

        delta = next_obs_t - obs_t
        error = delta - memory @ self.weights.t()

        valid_error = error[valid]
        num_valid = valid_error.shape[0]
        loss = valid_error.square().sum(dim = -1).mean().item()

        # exact gradient of mean_valid ||delta - m @ W^T||^2 w.r.t. m
        grad = (-2.0 / num_valid) * (error @ self.weights)
        updated = memory - self.lr * grad.clamp(-1.0, 1.0)
        updated[~valid] = 0.0
        updated.clamp_(-5.0, 5.0)

        if exists(indices):
            self.memory[indices] = updated
        else:
            self.memory.copy_(updated)

        return loss


class BaldwinNEAT(NEAT):
    """NEAT with `[x, m]` as controller input.

    `ttt = False` freezes `m` at zero: same input shape, no lifetime adaptation.
    """

    def __init__(
        self,
        *dims: int,
        pop_size: int,
        num_memory: int = 4,
        memory_lr: float = 0.05,
        ttt: bool = True,
        carry_across_episodes: bool = False,
        memory_seed: int | None = None,
        **kwargs
    ):
        assert len(dims) >= 2

        self.memory = PredictiveCodingMemory(
            dims[0],
            pop_size,
            num_memory = num_memory,
            lr = memory_lr,
            ttt = ttt,
            seed = memory_seed
        )
        self.carry_across_episodes = carry_across_episodes

        super().__init__(self.memory.state_dim, *dims[1:], pop_size = pop_size, **kwargs)

    def reset_recurrent_state(self):
        super().reset_recurrent_state()
        self.memory.reset()

    def reset_episode(self):
        super().reset_recurrent_state()
        if not self.carry_across_episodes:
            self.memory.reset()

    def set_ttt(self, enabled: bool):
        self.memory.set_ttt(enabled)
        return self

    def observe_transition(self, obs, next_obs, dones = None, indices = None):
        return self.memory.update(obs, next_obs, dones = dones, indices = indices)

    def forward(self, state, *args, **kwargs):
        state = self.memory.observe(state)
        return super().forward(state, *args, **kwargs)

    def single_forward(self, index: int, state, *args, **kwargs):
        resolved = self._resolve_index(index)
        state = self.memory.observe(state, indices = [resolved])
        return super().single_forward(resolved, state, *args, **kwargs)
