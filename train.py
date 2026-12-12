"""Symbolic regression training entry point."""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, replace
from datetime import datetime
import math
from pathlib import Path
import re
import signal
from typing import Literal
from uuid import uuid4

import numpy as np
from openpyxl import Workbook
import torch

from replay_buffer import (
    HindsightReplayBuffer,
    Transition,
    hindsight_replay_count,
)
from numeric_match import within_absolute_threshold
from sr_dqn import DoubleDuelingDQN
from symbolic_env import SymbolicRegressionEnv


DEFAULT_TRAJECTORIES_PER_RUN = 200_000
FIXED_SAMPLE_COUNT = 20
DEFAULT_RESULTS_DIR = Path(__file__).resolve().with_name("results")
DEFAULT_MODEL_PATH = Path("d3qn_symbolic.pt")
TrainingMode = Literal[
    "her-binary",
    "her-nobinary",
    "noher-binary",
    "noher-nobinary",
]
VARIABLE_NAME = re.compile(r"x([1-9][0-9]*)\Z")


@dataclass(frozen=True)
class TrainConfig:
    max_trajectories: int = DEFAULT_TRAJECTORIES_PER_RUN
    num_runs: int = 10
    epsilon: float = 0.4
    unary_probability: float = 0.1
    max_tokens: int = 25
    training_mode: TrainingMode = "her-binary"
    replay_capacity: int = 500_000
    batch_size: int = 256
    learning_starts: int = 4_000
    updates_per_episode: int = 1
    learning_rate: float = 1e-4
    tau: float = 1e-3
    discount_retention: float = 0.1
    her_k: int | None = None
    value_limit: float = 1e4
    unary_penalty_depth: int = 3
    add_noisy: bool = False
    noisy_ratio: float = 0.01
    match_threshold: float = 1e-10
    noisy_false_positive_limit: int = 100_000
    torch_threads: int = 1
    torchscript: bool = False
    print_every_expression: bool = True
    seed: int | None = None


class SymbolicRegressionTrainer:
    def __init__(
        self,
        x: np.ndarray,
        target: np.ndarray,
        config: TrainConfig,
        *,
        device: str | None = None,
    ) -> None:
        if config.max_trajectories <= 0:
            raise ValueError("trajectories per run must be positive")
        if config.torch_threads <= 0:
            raise ValueError("torch_threads must be positive")
        if config.num_runs <= 0:
            raise ValueError("num_runs must be positive")
        if config.learning_starts < 0:
            raise ValueError("learning_starts must be non-negative")
        if not 0.0 <= config.unary_probability <= 1.0:
            raise ValueError("unary_probability must be in [0, 1]")
        if config.training_mode not in {
            "her-binary",
            "her-nobinary",
            "noher-binary",
            "noher-nobinary",
        }:
            raise ValueError(
                "training_mode must be her-binary, her-nobinary, "
                "noher-binary, or noher-nobinary"
            )
        if config.noisy_ratio < 0.0:
            raise ValueError("noisy_ratio must be non-negative")
        if config.match_threshold < 0.0:
            raise ValueError("match_threshold must be non-negative")
        if config.noisy_false_positive_limit <= 0:
            raise ValueError("noisy_false_positive_limit must be positive")
        if not 0.0 < config.discount_retention <= 1.0:
            raise ValueError("discount_retention must be in (0, 1]")
        if config.replay_capacity <= 0:
            raise ValueError("replay_capacity must be positive")
        if config.unary_penalty_depth < 1:
            raise ValueError("unary_penalty_depth must be positive")
        torch.set_num_threads(config.torch_threads)
        self.config = config
        self.x = np.asarray(x).copy()
        self.target = np.asarray(target).copy()
        self._target_flat = self.target.reshape(-1)
        self.device = device
        self.rng: np.random.Generator
        self.env: SymbolicRegressionEnv
        self.agent: DoubleDuelingDQN
        self.replay: HindsightReplayBuffer
        self.noisy_target = self.target.copy()
        self.sampled_noise_threshold = 0.0
        self.reward_match_threshold = config.match_threshold
        self.stopped_early = False
        self.best_mse = math.inf
        self.best_expression: str | None = None
        self._best_simplified_expression: str | None = None
        self.last_expression_mse = math.inf
        self.generated_trajectories = 0
        self._reset_independent_run(0)

    def _reset_independent_run(self, run_index: int) -> None:
        """Initialize an independent training run."""
        run_seed = (
            None
            if self.config.seed is None
            else self.config.seed + run_index
        )
        self.rng = np.random.default_rng(run_seed)
        if run_seed is not None:
            torch.manual_seed(run_seed)
        if self.config.add_noisy:
            self.noisy_target, self.sampled_noise_threshold = _make_noisy_target(
                self.target,
                self.config.noisy_ratio,
                self.rng,
            )
            self.reward_match_threshold = self.sampled_noise_threshold
        else:
            self.noisy_target = self.target.copy()
            self.sampled_noise_threshold = 0.0
            self.reward_match_threshold = self.config.match_threshold
        self.env = SymbolicRegressionEnv(
            self.x,
            self.noisy_target,
            max_tokens=self.config.max_tokens,
            min_success_tokens=5,
            match_threshold=self.reward_match_threshold,
            value_limit=self.config.value_limit,
            unary_penalty_depth=self.config.unary_penalty_depth,
            unary_probability=self.config.unary_probability,
            reward_mode=(
                "dsr_nrmse"
                if self.config.training_mode
                in {"her-nobinary", "noher-nobinary"}
                else "binary"
            ),
        )
        gamma = self.config.discount_retention ** (
            1.0 / self.config.max_tokens
        )
        self.agent = DoubleDuelingDQN(
            self.env.state_dim,
            self.env.action_dim,
            learning_rate=self.config.learning_rate,
            gamma=gamma,
            tau=self.config.tau,
            device=self.device,
            use_torchscript=self.config.torchscript,
        )
        her_k = (
            hindsight_replay_count(self.config.max_tokens)
            if self.config.her_k is None
            else self.config.her_k
        )
        self.replay = HindsightReplayBuffer(
            self.config.replay_capacity,
            sample_count=self.env.sample_count,
            max_stack_size=self.env.max_stack_size,
            her_k=her_k,
            reward_threshold=self.reward_match_threshold,
            seed=run_seed,
        )

    def train(self) -> str | None:
        total_trajectory_number = 0
        run_budgets = _trajectory_budgets(
            self.config.max_trajectories, self.config.num_runs
        )
        for run_index, run_budget in enumerate(run_budgets):
            if run_budget == 0:
                continue
            if run_index > 0:
                self._reset_independent_run(run_index)
            print(
                f"Starting independent run {run_index + 1}/{self.config.num_runs} "
                f"(trajectory budget: {run_budget})",
                flush=True,
            )
            print(
                f"training_mode={self.config.training_mode}",
                flush=True,
            )
            if self.config.add_noisy:
                print(
                    "Noisy-target mode: "
                    f"ratio={self.config.noisy_ratio} "
                    f"sampled_noise_threshold={self.sampled_noise_threshold} "
                    f"reward_threshold={self.reward_match_threshold} "
                    f"clean_threshold={self.config.match_threshold} "
                    f"her_threshold={self.reward_match_threshold}",
                    flush=True,
                )
            noisy_false_positives: list[str] = []

            for run_trajectory_number in range(1, run_budget + 1):
                total_trajectory_number += 1
                self.generated_trajectories = total_trajectory_number
                exploration_epsilon = _epsilon_for_trajectory(
                    run_trajectory_number,
                    self.config.learning_starts,
                    self.config.epsilon,
                )
                (
                    episode,
                    rollout_success,
                    expression,
                    episode_complete,
                ) = self._run_episode(exploration_epsilon)
                self._consider_best_expression(expression)
                if self.config.print_every_expression:
                    print(
                        f"run={run_index + 1}/{self.config.num_runs} "
                        f"trajectory={run_trajectory_number}/{run_budget} "
                        f"global_trajectory={total_trajectory_number} "
                        f"expression={expression}"
                    )

                if rollout_success and self.config.add_noisy:
                    achieved = self.env.achieved_goal()
                    clean_success = within_absolute_threshold(
                        achieved,
                        self.target,
                        self.config.match_threshold,
                    )
                    if not clean_success:
                        noisy_false_positives.append(expression or "<empty>")
                        print(
                            "Matched the noisy target but not the clean target; "
                            f"false_positive_count={len(noisy_false_positives)} "
                            f"expression={expression}",
                            flush=True,
                        )
                        if (
                            len(noisy_false_positives)
                            >= self.config.noisy_false_positive_limit
                        ):
                            self.stopped_early = True
                            print(
                                "Too many expressions matched only the noisy "
                                "target; stopping without success.",
                                flush=True,
                            )
                            return None
                        if episode:
                            episode[-1] = replace(episode[-1], reward=-10.0)
                        rollout_success = False

                if rollout_success:
                    simplified_expression = _simplify_generated_expression(
                        expression
                    )
                    print(
                        "Target expression found at "
                        f"run {run_index + 1}, trajectory "
                        f"{run_trajectory_number} "
                        f"(global trajectory {total_trajectory_number}): "
                        f"{expression} "
                        "simplified="
                        f"{simplified_expression}",
                        flush=True,
                    )
                    return expression

                episode_return = sum(
                    transition.reward for transition in episode
                )
                self.replay.add_episode(
                    episode,
                    add_hindsight=_use_hindsight_for_episode(
                        self.config.training_mode,
                        episode_return,
                        episode_complete,
                    ),
                )

                if (
                    run_trajectory_number > self.config.learning_starts
                    and len(self.replay) >= self.config.batch_size
                ):
                    for _ in range(self.config.updates_per_episode):
                        batch = self.replay.sample(self.config.batch_size)
                        self.agent.update(batch, collect_stats=False)

                if run_trajectory_number % 1_000 == 0:
                    print(
                        f"run={run_index + 1}/{self.config.num_runs} "
                        f"trajectory={run_trajectory_number}/{run_budget} "
                        f"global_trajectory={total_trajectory_number} "
                        f"best_mse={self.best_mse:.12g} "
                        "best_simplified="
                        f"{self.best_simplified_expression}"
                    )
        return None

    def _consider_best_expression(self, expression: str | None) -> None:
        """Update the best expression."""
        self.last_expression_mse = math.inf
        if expression is None or not self.env.stack:
            return
        prediction = np.asarray(self.env.stack[0].values, dtype=np.float64)
        try:
            target_flat = self._target_flat
        except AttributeError:
            target_flat = np.asarray(self.target, dtype=np.float64).reshape(-1)
        error = prediction - target_flat
        mse = float(np.mean(np.square(error)))
        self.last_expression_mse = mse
        if not np.isfinite(mse) or mse >= self.best_mse:
            return
        self.best_mse = mse
        self.best_expression = expression
        self._best_simplified_expression = None

    @property
    def best_simplified_expression(self) -> str | None:
        """Return the simplified form of the best expression."""
        if (
            self._best_simplified_expression is None
            and self.best_expression is not None
        ):
            self._best_simplified_expression = _simplify_generated_expression(
                self.best_expression
            )
        return self._best_simplified_expression

    @best_simplified_expression.setter
    def best_simplified_expression(self, value: str | None) -> None:
        self._best_simplified_expression = value

    def _run_episode(
        self, epsilon: float | None = None
    ) -> tuple[list[Transition], bool, str | None, bool]:
        state, valid_mask = self.env.reset()
        transitions: list[Transition] = []
        rollout_success = False
        terminal_expression: str | None = None
        complete_expression = False
        exploration_epsilon = self.config.epsilon if epsilon is None else epsilon

        if self.env.current_is_goal():
            return transitions, True, self.env.expression(), True

        with np.errstate(all="ignore"):
            while not self.env.done:
                if self.rng.random() < exploration_epsilon:
                    action = self.env.sample_balanced_action(valid_mask, self.rng)
                else:
                    action = self.agent.greedy_action(state, valid_mask)
                result = self.env.step(action, _errors_ignored=True)

                transitions.append(
                    Transition(
                        state=state,
                        action=action,
                        reward=result.reward,
                        next_state=result.state,
                        done=result.done,
                        next_mask=result.valid_mask,
                    )
                )
                state = result.state
                valid_mask = result.valid_mask
                rollout_success = result.success
                terminal_expression = result.expression
                complete_expression = result.complete_expression

        return (
            transitions,
            rollout_success,
            terminal_expression,
            complete_expression,
        )


def evaluate_target(expression: str, variables: dict[str, np.ndarray]) -> np.ndarray:
    """Evaluate the target expression."""
    tree = ast.parse(expression, mode="eval")
    binary = {
        ast.Add: np.add,
        ast.Sub: np.subtract,
        ast.Mult: np.multiply,
        ast.Div: np.divide,
        ast.Pow: np.power,
    }
    unary_functions = {
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "log": np.log,
    }

    def visit(node: ast.AST):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Name) and node.id in variables:
            return variables[node.id]
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in unary_functions
            and len(node.args) == 1
        ):
            return unary_functions[node.func.id](visit(node.args[0]))
        raise ValueError(f"Unsupported target syntax: {ast.dump(node)}")

    result = np.asarray(visit(tree), dtype=np.float64)
    if result.ndim == 0:
        sample_count = next(iter(variables.values())).size
        result = np.full(sample_count, float(result))
    if not np.all(np.isfinite(result)):
        raise ValueError("The target expression produced non-finite values")
    return result


def infer_variable_count(expression: str) -> int:
    """Identify and validate variables in the target expression."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"Invalid target expression: {error.msg}") from error

    indices = {
        int(match.group(1))
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and (match := VARIABLE_NAME.fullmatch(node.id)) is not None
    }
    if not indices:
        raise ValueError(
            "The target expression must contain at least one variable named x1 to x4"
        )
    variable_count = max(indices)
    if variable_count > 4:
        raise ValueError("At most four variables (x1 to x4) are supported")
    expected = set(range(1, variable_count + 1))
    if indices != expected:
        missing = ", ".join(f"x{index}" for index in sorted(expected - indices))
        raise ValueError(
            "Target variables must be contiguous from x1; "
            f"missing {missing}"
        )
    return variable_count


def build_training_data(
    expression: str,
    sample_min: float,
    sample_max: float,
    sample_count: int,
    seed: int | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate training samples."""
    sample_count = FIXED_SAMPLE_COUNT
    if not np.isfinite(sample_min) or not np.isfinite(sample_max):
        raise ValueError("sample bounds must be finite")
    if sample_min >= sample_max:
        raise ValueError("sample-min must be smaller than sample-max")

    variable_count = infer_variable_count(expression)
    rng = np.random.default_rng(seed)
    x = rng.uniform(
        sample_min,
        sample_max,
        size=(sample_count, variable_count),
    )
    variables = {
        f"x{index + 1}": x[:, index] for index in range(variable_count)
    }
    target = evaluate_target(expression, variables)
    return x, target, variable_count


def _simplify_generated_expression(expression: str) -> str:
    """Simplify a generated expression."""
    import sympy as sp

    symbols = {f"x{index}": sp.Symbol(f"x{index}") for index in range(1, 5)}
    functions = {
        "sin": sp.sin,
        "cos": sp.cos,
        "exp": sp.exp,
        "log": sp.log,
    }
    try:
        parsed = sp.sympify(expression, locals={**symbols, **functions})
        return sp.sstr(sp.simplify(parsed))
    except (sp.SympifyError, TypeError, ValueError):
        return expression


def _trajectory_budgets(
    trajectories_per_run: int, num_runs: int
) -> list[int]:
    """Return the search budget for each independent run."""
    if trajectories_per_run <= 0 or num_runs <= 0:
        raise ValueError(
            "trajectories_per_run and num_runs must be positive"
        )
    return [trajectories_per_run] * num_runs


def _use_hindsight_for_episode(
    training_mode: TrainingMode,
    episode_return: float,
    complete_expression: bool,
) -> bool:
    """Determine whether to use hindsight replay for this trajectory."""
    if training_mode in {"noher-binary", "noher-nobinary"}:
        return False
    if training_mode == "her-nobinary":
        return bool(complete_expression and episode_return >= 0.0)
    return episode_return == 0.0


def _epsilon_for_trajectory(
    trajectory_number: int, warmup_trajectories: int, fixed_epsilon: float
) -> float:
    """Compute the exploration probability for the current trajectory."""
    if trajectory_number <= 0 or warmup_trajectories < 0:
        raise ValueError("trajectory_number must be positive and warm-up non-negative")
    return (
        1.0
        if trajectory_number <= warmup_trajectories + 1
        else fixed_epsilon
    )


def _round_up_to_one_digit_unit(value: float) -> float:
    """Adjust the noise threshold."""
    if value == 0.0:
        return 0.0
    if value > 1.0:
        return round(value, 1) + 0.1
    exponent = math.floor(math.log10(abs(value)))
    unit = 10.0**exponent
    return math.ceil(value / unit) * unit


def _make_noisy_target(
    clean_target: np.ndarray,
    noisy_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Generate target data with noise."""
    clean = np.asarray(clean_target, dtype=np.float64)
    rms = float(np.sqrt(np.mean(clean**2)))
    noise = rng.normal(loc=0.0, scale=noisy_ratio * rms, size=clean.shape)
    noisy_target = clean + noise
    max_absolute_noise = float(np.max(np.abs(noise)))
    reward_atol = round(
        _round_up_to_one_digit_unit(max_absolute_noise), 10
    )
    return noisy_target, reward_atol


def _save_search_result(
    results_dir: Path,
    *,
    target: str,
    expression: str | None,
    simplified_expression: str | None,
    mse: float,
) -> Path:
    """Save search results."""
    resolved_results_dir = results_dir.expanduser().resolve()
    resolved_results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    result_file = resolved_results_dir / (
        f"search_results_{timestamp}_{uuid4().hex[:8]}.xlsx"
    )
    finite_mse = float(mse) if np.isfinite(mse) else None
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Results"
    sheet.append(("Target Expression", "Best Expression", "Simplified Expression", "MSE"))
    sheet.append((target, expression, simplified_expression, finite_mse))
    for column in ("A", "B", "C"):
        sheet.column_dimensions[column].width = 50
    sheet.column_dimensions["D"].width = 24
    workbook.save(result_file)
    workbook.close()
    return result_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--target",
        default="x1**5 + x1**4 + x1**3 + x1**2 + x1",
        help="target expression using contiguous variables x1 through x4",
    )
    parser.add_argument(
        "--sample-min",
        "--x-min",
        dest="sample_min",
        type=float,
        default=-1.0,
        help="inclusive lower bound of the uniform input sampling range",
    )
    parser.add_argument(
        "--sample-max",
        "--x-max",
        dest="sample_max",
        type=float,
        default=1.0,
        help="exclusive upper bound of the uniform input sampling range",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=FIXED_SAMPLE_COUNT,
        help="number of independently sampled points per variable",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=TrainConfig.max_tokens,
        help=(
            "expression length limit (at least 2); use 25 for short "
            "expressions or 50 for long expressions"
        ),
    )
    parser.add_argument(
        "--device", default=None, help="CUDA device, for example cuda:0 or cuda:1"
    )
    parser.add_argument(
        "--add-noisy",
        action="store_true",
        default=TrainConfig.add_noisy,
        help="add Gaussian noise to target values (disabled by default)",
    )
    parser.add_argument(
        "--noisy-ratio",
        type=float,
        default=TrainConfig.noisy_ratio,
        help=(
            "noise standard deviation as a fraction of the clean target RMS "
            "(default: %(default)s; only used with --add-noisy)"
        ),
    )
    args = parser.parse_args()
    if args.max_tokens < 2:
        parser.error("--max-tokens must be at least 2")
    if not math.isfinite(args.noisy_ratio) or args.noisy_ratio < 0.0:
        parser.error("--noisy-ratio must be a finite, non-negative number")
    if args.add_noisy and args.noisy_ratio == 0.0:
        parser.error("--noisy-ratio must be positive when --add-noisy is enabled")
    args.samples = FIXED_SAMPLE_COUNT
    return args


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        max_tokens=args.max_tokens,
        add_noisy=args.add_noisy,
        noisy_ratio=args.noisy_ratio,
    )
    x, target, variable_count = build_training_data(
        args.target,
        args.sample_min,
        args.sample_max,
        args.samples,
        config.seed,
    )
    print(
        f"target={args.target} variables={variable_count} "
        f"sample_range=[{args.sample_min}, {args.sample_max})",
        flush=True,
    )
    trainer = SymbolicRegressionTrainer(x, target, config, device=args.device)
    def interrupt_training(signum, frame):
        print(f"Stop signal received: {signal.Signals(signum).name} ({signum}), pid={__import__('os').getpid()}", flush=True)
        raise KeyboardInterrupt

    handled_signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)
    previous_handlers = {sig: signal.signal(sig, interrupt_training) for sig in handled_signals}
    try:
        expression = trainer.train()
    except KeyboardInterrupt:
        print("Interrupted: saving the best result.", flush=True)
        raise SystemExit(130)
    finally:
        try:
            for sig in handled_signals:
                signal.signal(sig, signal.SIG_IGN)
            result_file = _save_search_result(
                DEFAULT_RESULTS_DIR,
                target=args.target,
                expression=trainer.best_expression,
                simplified_expression=trainer.best_simplified_expression,
                mse=trainer.best_mse,
            )
            print(f"Result saved to {result_file}", flush=True)
        finally:
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
    if expression is not None:
        simplified_expression = _simplify_generated_expression(expression)
        print(
            "Search succeeded: reward=1 "
            f"expression={expression} simplified={simplified_expression}",
            flush=True,
        )
        return

    if trainer.best_expression is None:
        print(
            "No reward=1 expression was found, and no finite-MSE expression "
            "was generated.",
            flush=True,
        )
    else:
        print(
            "No reward=1 expression was found. "
            f"best_expression={trainer.best_expression} "
            f"best_simplified={trainer.best_simplified_expression} "
            f"best_mse={trainer.best_mse:.12g}",
            flush=True,
        )
    if trainer.stopped_early:
        return

    trainer.agent.save(str(DEFAULT_MODEL_PATH))
    total_budget = config.max_trajectories * config.num_runs
    print(
        "No exact expression found in "
        f"{total_budget} generated trajectories across "
        f"{config.num_runs} independent runs "
        f"({config.max_trajectories} per run)."
    )
    print(f"Model saved to {DEFAULT_MODEL_PATH}")


if __name__ == "__main__":
    main()
