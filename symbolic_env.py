"""Symbolic regression environment module."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np


TokenKind = Literal["binary", "unary", "variable"]
RewardMode = Literal["binary", "dsr_nrmse"]


@dataclass(frozen=True, slots=True)
class Token:
    name: str
    kind: TokenKind


@dataclass(slots=True)
class Node:
    values: np.ndarray
    unary_depth: int = 0
    expression: str = ""


@dataclass(frozen=True, slots=True)
class StepResult:
    state: np.ndarray
    reward: float
    done: bool
    success: bool
    complete_expression: bool
    expression: str | None
    valid_mask: np.ndarray


class TokenSpace:
    """Variable and operator definitions."""

    def __init__(self, variable_count: int) -> None:
        if not 1 <= variable_count <= 4:
            raise ValueError("variable_count must be between 1 and 4")
        self.tokens = [
            Token("+", "binary"),
            Token("-", "binary"),
            Token("*", "binary"),
            Token("/", "binary"),
            Token("sin", "unary"),
            Token("cos", "unary"),
            Token("exp", "unary"),
            Token("log", "unary"),
        ]
        self.tokens.extend(
            Token(f"x{index + 1}", "variable") for index in range(variable_count)
        )
        self.indices_by_kind = {
            kind: np.asarray(
                [i for i, token in enumerate(self.tokens) if token.kind == kind],
                dtype=np.int64,
            )
            for kind in ("unary", "binary", "variable")
        }

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, index: int) -> Token:
        return self.tokens[index]


class SymbolicRegressionEnv:
    """Environment for generating and evaluating symbolic expressions."""

    max_stack_size = 4
    state_slot_count = 8

    def __init__(
        self,
        x: np.ndarray,
        target: np.ndarray,
        *,
        max_tokens: int = 25,
        min_success_tokens: int = 5,
        match_threshold: float = 1e-10,
        value_limit: float = 1e4,
        zero_tolerance: float = 0.0,
        unary_penalty_depth: int = 3,
        unary_probability: float = 0.1,
        reward_mode: RewardMode = "binary",
    ) -> None:
        x_array = np.asarray(x, dtype=np.float64)
        if x_array.ndim == 1:
            x_array = x_array[:, None]
        if x_array.ndim != 2:
            raise ValueError("x must have shape [samples] or [samples, variables]")

        target_array = np.asarray(target, dtype=np.float64).reshape(-1)
        if x_array.shape[0] != target_array.size:
            raise ValueError("x and target must contain the same number of samples")
        if not np.all(np.isfinite(x_array)) or not np.all(np.isfinite(target_array)):
            raise ValueError("x and target must contain only finite values")
        if max_tokens < 2:
            raise ValueError("max_tokens must be at least 2")
        if min_success_tokens < 1:
            raise ValueError("min_success_tokens must be positive")
        if match_threshold < 0.0:
            raise ValueError("match_threshold must be non-negative")
        if value_limit <= 0:
            raise ValueError("value_limit must be positive")
        if unary_penalty_depth < 1:
            raise ValueError("unary_penalty_depth must be positive")
        if not 0.0 <= unary_probability <= 1.0:
            raise ValueError("unary_probability must be in [0, 1]")
        if reward_mode not in {"binary", "dsr_nrmse"}:
            raise ValueError("reward_mode must be 'binary' or 'dsr_nrmse'")
        self.x = x_array
        self.target = target_array
        self.sample_count, self.variable_count = self.x.shape
        self.max_tokens = max_tokens
        self.min_success_tokens = min_success_tokens
        self.match_threshold = match_threshold
        self.value_limit = value_limit
        self.zero_tolerance = zero_tolerance
        self.unary_penalty_depth = unary_penalty_depth
        self.unary_probability = unary_probability
        self.reward_mode = reward_mode
        self._target_variance = float(np.var(self.target))
        self.token_space = TokenSpace(self.variable_count)
        self.stack: list[Node] = []
        self.postfix_tokens: list[str] = []
        self.done = False
        self._goal_cache_node: Node | None = None
        self._goal_cache_result = False
        self._cached_mask: np.ndarray | None = None
        goal_slots = np.zeros(
            (self.max_stack_size, self.sample_count), dtype=np.float64
        )
        goal_slots[0] = self.target
        self._default_goal_flat = goal_slots.ravel()
        self._default_state = np.zeros(self.state_dim, dtype=np.float64)
        self._default_state[
            self.max_stack_size * self.sample_count :
        ] = self._default_goal_flat
        self._variable_values: list[np.ndarray] = []
        self._variable_range_exceeded: list[bool] = []
        for variable_index in range(self.variable_count):
            values = self.x[:, variable_index]
            range_exceeded = bool(
                np.any(values > self.value_limit)
                or np.any(values < -self.value_limit)
            )
            if range_exceeded:
                values = np.clip(values, -self.value_limit, self.value_limit)
            self._variable_values.append(values)
            self._variable_range_exceeded.append(range_exceeded)

    @property
    def state_dim(self) -> int:
        return self.state_slot_count * self.sample_count

    @property
    def action_dim(self) -> int:
        return len(self.token_space)

    @property
    def tokens_used(self) -> int:
        return len(self.postfix_tokens)

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        if self.variable_count == 1:
            self.stack = [Node(self.x[:, 0], unary_depth=0, expression="x1")]
            self.postfix_tokens = ["x1"]
        else:
            self.stack = []
            self.postfix_tokens = []
        self.done = False
        self._goal_cache_node = None
        self._goal_cache_result = False
        self._invalidate_action_cache()
        return self.state(), self.valid_action_mask()

    def current_is_goal(self) -> bool:
        if self.tokens_used < self.min_success_tokens or not self.stack:
            return False
        first_node = self.stack[0]
        if first_node is not self._goal_cache_node:
            self._goal_cache_node = first_node
            self._goal_cache_result = bool(
                np.all(
                    np.abs(first_node.values - self.target)
                    < self.match_threshold
                )
            )
        return self._goal_cache_result

    def state(self, goal: np.ndarray | None = None) -> np.ndarray:
        result = (
            self._default_state.copy()
            if goal is None
            else np.zeros(self.state_dim, dtype=np.float64)
        )
        for index, node in enumerate(self.stack):
            start = index * self.sample_count
            result[start : start + self.sample_count] = node.values

        goal_start = self.max_stack_size * self.sample_count
        if goal is not None:
            goal_array = np.asarray(goal, dtype=np.float64).reshape(-1)
            if goal_array.size == self.sample_count:
                result[goal_start : goal_start + self.sample_count] = goal_array
            elif goal_array.size == self.max_stack_size * self.sample_count:
                result[goal_start:] = goal_array
            else:
                raise ValueError("goal has an incompatible size")
        return result

    @property
    def goal_slice(self) -> slice:
        start = self.max_stack_size * self.sample_count
        return slice(start, start + self.max_stack_size * self.sample_count)

    def achieved_goal(self) -> np.ndarray:
        if not self.stack:
            raise RuntimeError("No expression node has been generated")
        return self.stack[0].values.copy()

    def expression(self) -> str | None:
        return self.stack[0].expression if self.stack else None

    def valid_action_mask(self) -> np.ndarray:
        if self._cached_mask is not None:
            return self._cached_mask

        mask = np.zeros(self.action_dim, dtype=bool)
        if self.done or self.tokens_used >= self.max_tokens:
            self._cached_mask = mask
            return mask

        stack_size = len(self.stack)
        new_token_count = self.tokens_used + 1
        remaining_tokens = self.max_tokens - new_token_count
        before_limit = new_token_count < self.max_tokens

        variable_stack_size = stack_size + 1
        if (
            stack_size < self.max_stack_size
            and variable_stack_size - 1 <= remaining_tokens
            and (before_limit or variable_stack_size == 1)
        ):
            mask[8:] = True

        if (
            stack_size >= 1
            and stack_size - 1 <= remaining_tokens
            and (before_limit or stack_size == 1)
        ):
            mask[4:8] = True
            if np.any(self.stack[-1].values <= 0.0):
                mask[7] = False

        binary_stack_size = stack_size - 1
        if (
            stack_size >= 2
            and binary_stack_size - 1 <= remaining_tokens
            and (before_limit or binary_stack_size == 1)
        ):
            mask[:4] = True
            if np.any(self.stack[-1].values == 0.0):
                mask[3] = False

        self._cached_mask = mask
        return mask

    def sample_balanced_action(
        self, valid_mask: np.ndarray, rng: np.random.Generator
    ) -> int:
        """Select a valid action using category probabilities."""
        unary_indices = self.token_space.indices_by_kind["unary"]
        binary_indices = self.token_space.indices_by_kind["binary"]
        variable_indices = self.token_space.indices_by_kind["variable"]
        legal_unary = unary_indices[valid_mask[unary_indices]]
        legal_binary = binary_indices[valid_mask[binary_indices]]
        legal_variable = variable_indices[valid_mask[variable_indices]]
        has_unary = legal_unary.size > 0
        has_binary = legal_binary.size > 0
        has_variable = legal_variable.size > 0
        class_count = int(has_unary) + int(has_binary) + int(has_variable)

        if class_count == 0:
            raise RuntimeError("No legal action can be sampled")

        if class_count == 1:
            if has_unary:
                group = legal_unary
            elif has_binary:
                group = legal_binary
            else:
                group = legal_variable
        elif has_unary:
            if rng.random() < self.unary_probability:
                group = legal_unary
            elif has_binary and has_variable:
                group = (
                    legal_binary
                    if int(rng.integers(2)) == 0
                    else legal_variable
                )
            elif has_binary:
                rng.integers(1)
                group = legal_binary
            else:
                rng.integers(1)
                group = legal_variable
        else:
            group = (
                legal_binary
                if int(rng.integers(2)) == 0
                else legal_variable
            )
        return int(group[int(rng.integers(group.size))])

    def step(
        self,
        action: int,
        valid_mask: np.ndarray | None = None,
        *,
        _errors_ignored: bool = False,
    ) -> StepResult:
        if self.done:
            raise RuntimeError("The episode is done; call reset() before step().")
        mask = self.valid_action_mask()
        if valid_mask is not None:
            supplied_mask = np.asarray(valid_mask, dtype=bool)
            if supplied_mask.shape != mask.shape or not np.array_equal(
                supplied_mask, mask
            ):
                raise ValueError("The supplied action mask is stale or malformed")
        if action < 0 or action >= self.action_dim or not bool(mask[action]):
            raise ValueError(f"Illegal action {action}; valid mask is {mask.astype(int)}")

        token = self.token_space[action]
        unary_depth_exceeded = False
        numeric_range_exceeded = False
        if token.kind == "variable":
            variable_index = int(token.name[1:]) - 1
            values = self._variable_values[variable_index]
            numeric_range_exceeded = self._variable_range_exceeded[
                variable_index
            ]
            self.stack.append(
                Node(
                    values,
                    unary_depth=0,
                    expression=token.name,
                )
            )
        elif token.kind == "unary":
            if _errors_ignored:
                candidate = self._candidate_result(token, assume_legal=True)
            else:
                with np.errstate(all="ignore"):
                    candidate = self._candidate_result(token, assume_legal=True)
            if candidate is None:
                raise RuntimeError("A masked unary action became invalid")
            values, numeric_range_exceeded = candidate
            operand = self.stack.pop()
            unary_depth = operand.unary_depth + 1
            self.stack.append(
                Node(
                    values,
                    unary_depth=unary_depth,
                    expression=f"{token.name}({operand.expression})",
                )
            )
            unary_depth_exceeded = unary_depth >= self.unary_penalty_depth
        else:
            if _errors_ignored:
                candidate = self._candidate_result(token, assume_legal=True)
            else:
                with np.errstate(all="ignore"):
                    candidate = self._candidate_result(token, assume_legal=True)
            if candidate is None:
                raise RuntimeError("A masked binary action became invalid")
            values, numeric_range_exceeded = candidate
            right = self.stack.pop()
            left = self.stack.pop()
            self.stack.append(
                Node(
                    values,
                    unary_depth=max(left.unary_depth, right.unary_depth),
                    expression=(
                        f"({left.expression} {token.name} "
                        f"{right.expression})"
                    ),
                )
            )
        self.postfix_tokens.append(token.name)
        self._invalidate_action_cache()

        next_state = self.state()
        exhausted = self.tokens_used >= self.max_tokens
        complete_at_penultimate = bool(
            len(self.stack) == 1 and self.tokens_used == self.max_tokens - 1
        )
        structurally_terminal = bool(complete_at_penultimate or exhausted)
        invalid_terminal = bool(
            numeric_range_exceeded or unary_depth_exceeded
        )

        if self.reward_mode == "dsr_nrmse":
            terminal_complete_expression = bool(
                structurally_terminal and len(self.stack) == 1
            )
            success = self.current_is_goal()
            if success:
                reward = 1.0
            elif invalid_terminal:
                reward = -1.0
            elif terminal_complete_expression:
                reward = self.dsr_nrmse_reward(self.stack[0].values)
            else:
                reward = 0.0
            self.done = bool(
                success or invalid_terminal or structurally_terminal
            )
            complete_expression = bool(
                self.done and not invalid_terminal and len(self.stack) == 1
            )
        else:
            success = self.current_is_goal()
            reward = (
                1.0
                if success
                else (-1.0 if invalid_terminal else 0.0)
            )
            self.done = bool(
                success or invalid_terminal or structurally_terminal
            )
            complete_expression = bool(
                self.done and not invalid_terminal and len(self.stack) == 1
            )
        next_mask = (
            np.zeros(self.action_dim, dtype=bool)
            if self.done
            else self.valid_action_mask()
        )
        return StepResult(
            state=next_state,
            reward=reward,
            done=self.done,
            success=bool(success),
            complete_expression=complete_expression,
            expression=self.expression() if self.done else None,
            valid_mask=next_mask,
        )

    def dsr_nrmse_reward(self, prediction: np.ndarray) -> float:
        """Compute rewards from normalized error."""
        prediction_array = np.asarray(prediction, dtype=np.float64).reshape(-1)
        mse = float(np.mean(np.square(self.target - prediction_array)))
        if self._target_variance == 0.0:
            return 1.0 if mse == 0.0 else 0.0
        nrmse = math.sqrt(mse / self._target_variance)
        return float(1.0 / (1.0 + nrmse))

    def _candidate_result(
        self, token: Token, *, assume_legal: bool = False
    ) -> tuple[np.ndarray, bool] | None:
        if token.kind == "unary":
            values = self.stack[-1].values
            if (
                not assume_legal
                and token.name == "log"
                and np.any(values <= 0.0)
            ):
                return None
        else:
            left, right = self.stack[-2].values, self.stack[-1].values
            if (
                not assume_legal
                and token.name == "/"
                and np.any(right == 0.0)
            ):
                return None

        if token.kind == "unary":
            result = self._apply_unary(token.name, values)
            result_min = np.min(result)
            result_max = np.max(result)
            range_exceeded = bool(
                not np.isfinite(result_min)
                or not np.isfinite(result_max)
                or result_max > self.value_limit
                or result_min < -self.value_limit
            )
            if range_exceeded:
                result = np.nan_to_num(
                    result,
                    nan=-self.value_limit,
                    posinf=self.value_limit,
                    neginf=-self.value_limit,
                    copy=False,
                )
                np.clip(
                    result,
                    -self.value_limit,
                    self.value_limit,
                    out=result,
                )
        else:
            result = self._apply_binary(token.name, left, right)
            result_min = np.min(result)
            result_max = np.max(result)
            range_exceeded = bool(
                not np.isfinite(result_min)
                or not np.isfinite(result_max)
                or result_max > self.value_limit
                or result_min < -self.value_limit
            )
            if range_exceeded:
                result = np.nan_to_num(
                    result,
                    nan=1.0,
                    posinf=self.value_limit,
                    neginf=-self.value_limit,
                    copy=False,
                )
                np.clip(
                    result,
                    -self.value_limit,
                    self.value_limit,
                    out=result,
                )
        return result, range_exceeded

    def _invalidate_action_cache(self) -> None:
        self._cached_mask = None

    @staticmethod
    def _apply_unary(operator: str, values: np.ndarray) -> np.ndarray:
        if operator == "sin":
            return np.sin(values)
        if operator == "cos":
            return np.cos(values)
        if operator == "exp":
            return np.exp(values)
        return np.log(values)

    @staticmethod
    def _apply_binary(
        operator: str, left: np.ndarray, right: np.ndarray
    ) -> np.ndarray:
        if operator == "+":
            return np.add(left, right)
        if operator == "-":
            return np.subtract(left, right)
        if operator == "*":
            return np.multiply(left, right)
        return np.divide(left, right)
