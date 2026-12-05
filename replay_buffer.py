"""Experience replay module."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    next_mask: np.ndarray


class _TransitionView:
    """View of replay data."""

    def __init__(self, replay: "HindsightReplayBuffer") -> None:
        self._replay = replay

    def __len__(self) -> int:
        return len(self._replay)

    def __getitem__(self, index: int) -> Transition:
        return self._replay.get_transition(index)

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]


def hindsight_replay_count(max_tokens: int) -> int:
    """Compute the hindsight replay count from the expression length."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    return (4 * max_tokens + 24) // 25


class HindsightReplayBuffer:
    """Hindsight experience replay buffer."""

    def __init__(
        self,
        capacity: int,
        sample_count: int,
        max_stack_size: int = 4,
        her_k: int = 4,
        reward_threshold: float = 1e-10,
        seed: int | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if her_k < 0:
            raise ValueError("her_k must be non-negative")
        if reward_threshold < 0.0:
            raise ValueError("reward_threshold must be non-negative")
        self.capacity = capacity
        self._states: np.ndarray | None = None
        self._actions: np.ndarray | None = None
        self._rewards: np.ndarray | None = None
        self._next_states: np.ndarray | None = None
        self._dones: np.ndarray | None = None
        self._next_masks: np.ndarray | None = None
        self._size = 0
        self._next_index = 0
        self.buffer = _TransitionView(self)
        self.sample_count = sample_count
        self.max_stack_size = max_stack_size
        self.goal_width = max_stack_size * sample_count
        self.her_k = her_k
        self.reward_threshold = reward_threshold
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    def add_episode(
        self,
        episode: list[Transition],
        *,
        add_hindsight: bool = True,
    ) -> None:
        if not episode:
            return
        if (
            not add_hindsight
            or self.her_k == 0
            or any(transition.reward == 1 for transition in episode)
        ):
            self._append_many(episode)
            return

        episode_length = len(episode)
        achieved_goals = np.stack(
            [
                transition.next_state[: self.goal_width]
                for transition in episode
            ]
        )
        total_count = episode_length + sum(
            min(self.her_k, episode_length - step_index)
            for step_index in range(episode_length)
        )
        state_size = np.asarray(episode[0].state).size
        action_size = np.asarray(episode[0].next_mask).size
        states = np.empty((total_count, state_size), dtype=np.float32)
        actions = np.empty(total_count, dtype=np.int64)
        rewards = np.empty(total_count, dtype=np.float32)
        next_states = np.empty((total_count, state_size), dtype=np.float32)
        dones = np.empty(total_count, dtype=np.float32)
        next_masks = np.empty((total_count, action_size), dtype=bool)
        self._ensure_storage(episode[0])
        cursor = 0
        goal_slice = slice(self.goal_width, 2 * self.goal_width)

        for step_index, transition in enumerate(episode):
            states[cursor] = transition.state
            actions[cursor] = transition.action
            rewards[cursor] = transition.reward
            next_states[cursor] = transition.next_state
            dones[cursor] = transition.done
            next_masks[cursor] = transition.next_mask
            cursor += 1
            replay_count = min(self.her_k, episode_length - step_index)
            future_indices = self.rng.integers(
                low=step_index,
                high=episode_length,
                size=replay_count,
            )
            next_achieved = achieved_goals[step_index]
            future_goals = achieved_goals[future_indices]
            future_rewards = np.all(
                np.abs(next_achieved - future_goals)
                < self.reward_threshold,
                axis=1,
            ).astype(np.int8, copy=False)
            block = slice(cursor, cursor + replay_count)
            states[block] = transition.state
            states[block, goal_slice] = future_goals
            actions[block] = transition.action
            rewards[block] = future_rewards
            next_states[block] = transition.next_state
            next_states[block, goal_slice] = future_goals
            dones[block] = np.logical_or(
                future_rewards == 1,
                future_indices == episode_length - 1,
            )
            next_masks[block] = transition.next_mask
            cursor += replay_count

        self._append_arrays(
            states, actions, rewards, next_states, dones, next_masks
        )

    def _append(self, transition: Transition) -> None:
        self._ensure_storage(transition)
        index = self._next_index
        self._states[index] = transition.state
        self._actions[index] = transition.action
        self._rewards[index] = transition.reward
        self._next_states[index] = transition.next_state
        self._dones[index] = transition.done
        self._next_masks[index] = transition.next_mask
        self._next_index = (self._next_index + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def _append_many(self, transitions: list[Transition]) -> None:
        """Append a batch of trajectory data."""
        if not transitions:
            return
        self._ensure_storage(transitions[0])
        count = len(transitions)
        state_size = np.asarray(transitions[0].state).size
        action_size = np.asarray(transitions[0].next_mask).size
        states = np.empty((count, state_size), dtype=np.float32)
        actions = np.empty(count, dtype=np.int64)
        rewards = np.empty(count, dtype=np.float32)
        next_states = np.empty((count, state_size), dtype=np.float32)
        dones = np.empty(count, dtype=np.float32)
        next_masks = np.empty((count, action_size), dtype=bool)
        for index, transition in enumerate(transitions):
            states[index] = transition.state
            actions[index] = transition.action
            rewards[index] = transition.reward
            next_states[index] = transition.next_state
            dones[index] = transition.done
            next_masks[index] = transition.next_mask
        self._append_arrays(
            states, actions, rewards, next_states, dones, next_masks
        )

    def _append_arrays(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
        next_masks: np.ndarray,
    ) -> None:
        """Append arrays of experience data."""
        count = int(actions.size)
        source_offset = 0
        while source_offset < count:
            chunk_count = min(count - source_offset, self.capacity)
            chunk_end = source_offset + chunk_count
            start = self._next_index
            first_count = min(chunk_count, self.capacity - start)
            first = slice(start, start + first_count)
            source_first = slice(source_offset, source_offset + first_count)
            self._states[first] = states[source_first]
            self._actions[first] = actions[source_first]
            self._rewards[first] = rewards[source_first]
            self._next_states[first] = next_states[source_first]
            self._dones[first] = dones[source_first]
            self._next_masks[first] = next_masks[source_first]

            second_count = chunk_count - first_count
            if second_count:
                second = slice(0, second_count)
                source_second = slice(source_offset + first_count, chunk_end)
                self._states[second] = states[source_second]
                self._actions[second] = actions[source_second]
                self._rewards[second] = rewards[source_second]
                self._next_states[second] = next_states[source_second]
                self._dones[second] = dones[source_second]
                self._next_masks[second] = next_masks[source_second]

            self._next_index = (start + chunk_count) % self.capacity
            self._size = min(self._size + chunk_count, self.capacity)
            source_offset = chunk_end

    def _ensure_storage(self, transition: Transition) -> None:
        state = np.asarray(transition.state, dtype=np.float32).reshape(-1)
        next_state = np.asarray(transition.next_state, dtype=np.float32).reshape(-1)
        next_mask = np.asarray(transition.next_mask, dtype=bool).reshape(-1)
        if state.size != next_state.size:
            raise ValueError("state and next_state sizes differ")

        if self._states is None:
            self._states = np.empty((self.capacity, state.size), dtype=np.float32)
            self._actions = np.empty(self.capacity, dtype=np.int64)
            self._rewards = np.empty(self.capacity, dtype=np.float32)
            self._next_states = np.empty(
                (self.capacity, state.size), dtype=np.float32
            )
            self._dones = np.empty(self.capacity, dtype=np.float32)
            self._next_masks = np.empty(
                (self.capacity, next_mask.size), dtype=bool
            )
            return

        if state.size != self._states.shape[1]:
            raise ValueError("transition state size changed")
        if next_mask.size != self._next_masks.shape[1]:
            raise ValueError("transition action-mask size changed")

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        if batch_size > len(self.buffer):
            raise ValueError("batch_size exceeds the replay buffer size")
        indices = self.rng.choice(
            self._size,
            size=batch_size,
            replace=False,
            shuffle=False,
        )
        return {
            "states": self._states[indices],
            "actions": self._actions[indices],
            "rewards": self._rewards[indices],
            "next_states": self._next_states[indices],
            "dones": self._dones[indices],
            "next_masks": self._next_masks[indices],
        }

    def get_transition(self, index: int) -> Transition:
        """Read experience data at the specified position."""
        if not -self._size <= index < self._size:
            raise IndexError("replay transition index out of range")
        if index < 0:
            index += self._size
        oldest = self._next_index if self._size == self.capacity else 0
        physical = (oldest + index) % self.capacity
        return Transition(
            state=self._states[physical].copy(),
            action=int(self._actions[physical]),
            reward=float(self._rewards[physical]),
            next_state=self._next_states[physical].copy(),
            done=bool(self._dones[physical]),
            next_mask=self._next_masks[physical].copy(),
        )

    def _current_slots(self, state: np.ndarray) -> np.ndarray:
        state_array = np.asarray(state, dtype=np.float64).reshape(-1)
        expected_size = 2 * self.goal_width
        if state_array.size != expected_size:
            raise ValueError(
                f"state has size {state_array.size}; expected {expected_size}"
            )
        return state_array[: self.goal_width]

    def _with_goal(self, state: np.ndarray, goal: np.ndarray) -> np.ndarray:
        result = state.copy()
        result[self.goal_width : 2 * self.goal_width] = goal
        return result
