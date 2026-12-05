"""Double Dueling DQN module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch
from torch import nn

from sr_mlp import MultiLayerPerceptron


class DuelingQNetwork(nn.Module):
    """Network for estimating action values."""

    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.feature_layer = MultiLayerPerceptron(state_dim)
        self.value_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1)
        )
        self.advantage_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, action_dim)
        )
        self._initialize_head(self.value_head)
        self._initialize_head(self.advantage_head)

    @staticmethod
    def _initialize_head(head: nn.Sequential) -> None:
        nn.init.kaiming_normal_(head[0].weight, mode="fan_in", nonlinearity="relu")
        nn.init.constant_(head[0].bias, 0.0)
        nn.init.kaiming_normal_(head[2].weight, mode="fan_in", nonlinearity="linear")
        nn.init.constant_(head[2].bias, 0.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        features = self.feature_layer(state)
        value = self.value_head(features)
        advantage = self.advantage_head(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


@dataclass(frozen=True, slots=True)
class UpdateStats:
    loss: float
    mean_q: float


class DoubleDuelingDQN:
    """Double DQN agent."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        tau: float = 1e-3,
        device: str | torch.device | None = None,
        use_torchscript: bool = False,
    ) -> None:
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(
            device
            or (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        )
        online = DuelingQNetwork(state_dim, action_dim).to(self.device)
        target = DuelingQNetwork(state_dim, action_dim).to(self.device)
        target.requires_grad_(False)
        if use_torchscript:
            self.online = torch.jit.script(online)
            self.target = torch.jit.script(target)
        else:
            self.online = online
            self.target = target
        self.target.eval()
        optimizer_options: dict[str, object] = {"lr": learning_rate}
        if self.device.type == "cuda":
            optimizer_options["fused"] = True
        else:
            optimizer_options["foreach"] = self.device.type == "cpu"
        self.optimizer = torch.optim.Adam(
            self.online.parameters(),
            **optimizer_options,
        )
        self._online_parameters = list(self.online.parameters())
        self._target_parameters = list(self.target.parameters())
        self._action_mask_cache: dict[bytes, torch.Tensor] = {}

    @torch.inference_mode()
    def greedy_action(self, state: np.ndarray, valid_mask: np.ndarray) -> int:
        """Select the valid action with the highest value."""
        valid_mask_array = np.asarray(valid_mask, dtype=bool)
        if not np.any(valid_mask_array):
            raise ValueError("No legal action is available.")
        mask_key = valid_mask_array.tobytes()
        mask = self._action_mask_cache.get(mask_key)
        if mask is None:
            mask = torch.as_tensor(
                valid_mask_array, dtype=torch.bool, device=self.device
            )
            self._action_mask_cache[mask_key] = mask
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        q_values = self.online(state_tensor).squeeze(0)
        q_values = q_values.masked_fill(~mask, -torch.inf)
        return int(q_values.argmax().item())

    def update(
        self,
        batch: Mapping[str, np.ndarray],
        *,
        collect_stats: bool = True,
    ) -> UpdateStats | None:
        states = torch.as_tensor(
            batch["states"], dtype=torch.float32, device=self.device
        )
        actions = torch.as_tensor(
            batch["actions"], dtype=torch.long, device=self.device
        ).unsqueeze(1)
        rewards = torch.as_tensor(
            batch["rewards"], dtype=torch.float32, device=self.device
        ).unsqueeze(1)
        next_states = torch.as_tensor(
            batch["next_states"], dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(
            batch["dones"], dtype=torch.float32, device=self.device
        ).unsqueeze(1)
        next_masks = torch.as_tensor(
            batch["next_masks"], dtype=torch.bool, device=self.device
        )

        predicted_q = self.online(states).gather(1, actions)

        with torch.no_grad():
            online_next = self.online(next_states).masked_fill(
                ~next_masks, -1e9
            )
            selected_actions = online_next.argmax(dim=1, keepdim=True)
            target_next = self.target(next_states).gather(1, selected_actions)
            targets = rewards + self.gamma * target_next * (1.0 - dones)

        loss = nn.functional.mse_loss(predicted_q, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=1.0)
        self.optimizer.step()
        self._soft_update()

        if collect_stats:
            return UpdateStats(
                float(loss.item()), float(predicted_q.mean().item())
            )
        return None

    @torch.no_grad()
    def _soft_update(self) -> None:
        torch._foreach_mul_(self._target_parameters, 1.0 - self.tau)
        torch._foreach_add_(
            self._target_parameters,
            self._online_parameters,
            alpha=self.tau,
        )

    def save(self, path: str) -> None:
        torch.save(
            {
                "online": self.online.state_dict(),
                "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )
