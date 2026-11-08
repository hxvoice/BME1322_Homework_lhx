#!/usr/bin/env python3
"""Directed checks for the experiment entry (``assignment3/main.py``).

They cover the metric accounting named in PLAN Phase 4 "Validation and Handoff":
early termination steps, reset state not counted as a B3 step, timeouts not
counted as B1 terminations, evaluation not mutating the agent, and the moving
average / aggregation helpers.  Only pure helpers are exercised with scripted
environments, so a full experiment run is not required.

Run as a script:   python -B assignment3/test/test_experiments.py
Or with pytest:    python -B -m pytest assignment3/test/test_experiments.py -q
"""

import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))          # .../assignment3/test
ASSIGNMENT_DIR = os.path.dirname(HERE)                     # .../assignment3
if ASSIGNMENT_DIR not in sys.path:
    sys.path.insert(0, ASSIGNMENT_DIR)

import main as experiment
from glucose_env import GlucoseEnv
from q_learning import QLearningAgent


class ScriptedEnv:
    """Minimal stand-in for GlucoseEnv with a fixed transition script."""

    def __init__(self, reset_state, transitions):
        self.reset_state = reset_state
        self.transitions = list(transitions)
        self.actions = ["w"]
        self.index = 0

    def reset(self):
        self.index = 0
        return self.reset_state

    def step(self, action):
        next_state, reward, done = self.transitions[self.index]
        self.index += 1
        return next_state, reward, done, {"t": self.index}


def test_metrics_count_b1_termination_and_exclude_reset_state():
    # reset returns B3 (must not count as a B3 step); last step enters B1
    script = [("B3", 1.0, False), ("B1", -10.0, True)]
    metrics = experiment.evaluate_policy(
        lambda state: "w", lambda seed: ScriptedEnv("B3", script), [0]
    )
    assert metrics["n_trajectories"] == 1
    assert metrics["total_steps"] == 2
    assert metrics["b3_steps"] == 1          # would be 2 if reset state counted
    assert abs(metrics["b3_ratio"] - 0.5) < 1e-12
    assert metrics["b1_terminations"] == 1
    assert abs(metrics["b1_termination_rate"] - 1.0) < 1e-12
    assert abs(metrics["mean_return"] - (-9.0)) < 1e-12


def test_timeout_is_not_a_b1_termination():
    script = [("B5", 0.5, False), ("B6", 0.5, True)]   # done but next state is not B1
    metrics = experiment.evaluate_policy(
        lambda state: "w", lambda seed: ScriptedEnv("B4", script), [0]
    )
    assert metrics["total_steps"] == 2
    assert metrics["b3_steps"] == 0
    assert metrics["b1_terminations"] == 0
    assert abs(metrics["b1_termination_rate"] - 0.0) < 1e-12
    assert abs(metrics["mean_return"] - 1.0) < 1e-12


def test_denominators_aggregate_over_trajectories():
    script = [("B3", 1.0, False), ("B1", -10.0, True)]
    metrics = experiment.evaluate_policy(
        lambda state: "w", lambda seed: ScriptedEnv("B3", script), [0, 1]
    )
    assert metrics["n_trajectories"] == 2
    assert metrics["total_steps"] == 4
    assert metrics["b3_steps"] == 2
    assert abs(metrics["b3_ratio"] - 0.5) < 1e-12
    assert metrics["b1_terminations"] == 2
    assert abs(metrics["b1_termination_rate"] - 1.0) < 1e-12
    assert abs(metrics["mean_return"] - (-9.0)) < 1e-12


def test_evaluation_does_not_change_the_agent():
    episodes = [[("B2", "w", 1.0, "B3", False), ("B3", "i1", 0.5, "B3", True)]]
    agent = QLearningAgent(["B1", "B2", "B3"], ["w", "g", "i1", "i2"],
                           gamma=0.9, alpha=0.5, seed=0)
    agent.learn(episodes)
    q_before = copy.deepcopy(agent.q_table)
    epsilon_before = agent.epsilon

    metrics = experiment.evaluate_policy(
        agent.get_policy, experiment.make_env, list(range(10000, 10005))
    )
    assert metrics["n_trajectories"] == 5
    assert metrics["total_steps"] > 0
    assert 0.0 <= metrics["b3_ratio"] <= 1.0
    assert 0.0 <= metrics["b1_termination_rate"] <= 1.0
    assert agent.q_table == q_before
    assert agent.epsilon == epsilon_before


def test_moving_average_and_aggregation():
    assert experiment.sliding_mean([1.0, 2.0, 3.0, 4.0, 5.0], 2) == [1.5, 2.5, 3.5, 4.5]
    assert experiment.sliding_mean([1.0, 2.0], 3) == []
    curve = experiment.sliding_mean([float(i) for i in range(2000)], 50)
    assert len(curve) == 1951
    assert abs(curve[0] - 24.5) < 1e-12            # mean of 0..49
    assert abs(curve[-1] - 1974.5) < 1e-12         # mean of 1950..1999

    means, stds = experiment.aggregate_curves([[1.0, 2.0], [3.0, 4.0]])
    assert means == [2.0, 3.0]
    assert stds == [1.0, 1.0]


def test_compare_policies_counts_non_terminal_states():
    policy_a = {state: "w" for state in experiment.STATES}
    policy_b = dict(policy_a)
    policy_a["B1"] = "g"
    policy_b["B1"] = "i2"      # B1 differences must be ignored (terminal state)
    policy_b["B2"] = "i1"      # the only real disagreement
    comparison = experiment.compare_policies(policy_a, policy_b)
    assert comparison["n_states"] == 8             # B1 excluded
    assert comparison["agreements"] == 7
    assert abs(comparison["rate"] - 0.875) < 1e-12
    assert comparison["disagreements"] == ["B2"]


def main():
    checks = [
        test_metrics_count_b1_termination_and_exclude_reset_state,
        test_timeout_is_not_a_b1_termination,
        test_denominators_aggregate_over_trajectories,
        test_evaluation_does_not_change_the_agent,
        test_moving_average_and_aggregation,
        test_compare_policies_counts_non_terminal_states,
    ]
    for check in checks:
        check()
        print(f"  [OK  ] {check.__name__}")


if __name__ == "__main__":
    main()
