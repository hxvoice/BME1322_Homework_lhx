#!/usr/bin/env python3
"""Directed checks for Part B (``assignment3/q_learning.py``).

They follow PLAN Phase 3 "Validation and Acceptance": single-step targets,
in-order offline learning, ties/incremental updates, B1-origin samples,
epsilon-greedy helpers, and the course interface.  All expected values are
hand-computed.

The test lives in ``assignment3/test/``; the agent modules are one level up and
the course checker must run from the project root.

Run as a script:   python -B assignment3/test/test_q_learning.py
Or with pytest:    python -B -m pytest assignment3/test/test_q_learning.py -q
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))          # .../assignment3/test
ASSIGNMENT_DIR = os.path.dirname(HERE)                     # .../assignment3
PROJECT_ROOT = os.path.dirname(ASSIGNMENT_DIR)             # contains assignment3/
if ASSIGNMENT_DIR not in sys.path:
    sys.path.insert(0, ASSIGNMENT_DIR)

from q_learning import QLearningAgent


def test_update_targets():
    """Non-terminal target bootstraps; terminal target is the reward only."""
    states = ["B2", "B3"]
    actions = ["w", "g"]
    agent = QLearningAgent(states, actions, gamma=0.5, alpha=0.5, seed=0)

    # Q(B3,w): target = 2.0 + 0.5 * max(0, 0) = 2.0 -> 0.5 * 2.0
    agent.update("B3", "w", 2.0, "B3", False)
    assert abs(agent.get_q_value("B3", "w") - 1.0) < 1e-12

    # Q(B2,w): next state B3 has max Q = 1.0 -> target = 1.0 + 0.5 * 1.0 = 1.5
    agent.update("B2", "w", 1.0, "B3", False)
    assert abs(agent.get_q_value("B2", "w") - 0.75) < 1e-12

    # done=True must NOT add gamma * max Q(B3) (that would give 0.75 as well)
    agent.update("B2", "g", 1.0, "B3", True)
    assert abs(agent.get_q_value("B2", "g") - 0.5) < 1e-12

    # the non-terminal pair above is untouched by the terminal update
    assert abs(agent.get_q_value("B2", "w") - 0.75) < 1e-12
    assert isinstance(agent.get_q_value("B2", "g"), float)


def test_learn_is_single_in_order_pass():
    """learn() applies updates in the given order and samples no actions."""
    states = ["B2", "B3"]
    actions = ["w", "g"]
    ordered = [[("B3", "w", 2.0, "B3", False), ("B2", "w", 0.0, "B3", False)]]
    reversed_order = [[("B2", "w", 0.0, "B3", False), ("B3", "w", 2.0, "B3", False)]]

    agent = QLearningAgent(states, actions, gamma=0.5, alpha=0.5, seed=0)
    agent.learn(ordered)
    # B3 updated first (1.0), so B2 bootstraps from it: 0.5 * (0 + 0.5 * 1.0)
    assert abs(agent.get_q_value("B3", "w") - 1.0) < 1e-12
    assert abs(agent.get_q_value("B2", "w") - 0.25) < 1e-12

    # reversed order: B2 is updated while Q(B3) is still zero -> stays 0.0
    other = QLearningAgent(states, actions, gamma=0.5, alpha=0.5, seed=0)
    other.learn(reversed_order)
    assert abs(other.get_q_value("B3", "w") - 1.0) < 1e-12
    assert abs(other.get_q_value("B2", "w") - 0.0) < 1e-12

    # unvisited pairs stay zero and are returned as float
    assert other.get_q_value("B2", "g") == 0.0
    assert isinstance(other.get_q_value("B2", "g"), float)

    # learn() calls update exactly once per transition and draws no randoms
    counted = QLearningAgent(states, actions, gamma=0.5, alpha=0.5, seed=0)
    calls = []
    original_update = counted.update

    def counting_update(*args):
        calls.append(args)
        return original_update(*args)

    counted.update = counting_update
    rng_state_before = counted._rng.getstate()
    counted.learn(ordered)
    assert len(calls) == 2, calls
    assert counted._rng.getstate() == rng_state_before


def test_ties_incremental_and_b1_origin():
    """Tie-breaking order, incremental updates on the same table, B1 samples."""
    states = ["B1", "B2"]
    actions = ["w", "g", "i1", "i2"]
    agent = QLearningAgent(states, actions, gamma=0.5, alpha=0.5, seed=0)

    agent.update("B2", "w", 1.0, "B2", True)    # Q = 0.5
    agent.update("B2", "g", 1.0, "B2", True)    # Q = 0.5 -> tie
    assert abs(agent.get_q_value("B2", "w") - 0.5) < 1e-12
    assert abs(agent.get_q_value("B2", "g") - 0.5) < 1e-12
    assert agent.get_policy("B2") == "w"        # first action in `actions`

    # second update on the same pair: 0.5 + 0.5 * (1.0 - 0.5) = 0.75
    agent.update("B2", "w", 1.0, "B2", True)
    assert abs(agent.get_q_value("B2", "w") - 0.75) < 1e-12
    assert agent.get_policy("B2") == "w"

    # B1 may be returned by reset(): its outgoing experience is learned normally
    agent.update("B1", "w", -1.0, "B2", True)
    assert abs(agent.get_q_value("B1", "w") + 0.5) < 1e-12
    # greedy over a negative value: the still-zero actions win, first one is "g"
    assert agent.get_policy("B1") == "g"
    assert agent.get_q_value("B1", "i2") == 0.0


def test_online_helpers():
    """epsilon-greedy selection, reproducibility, fixed vs decaying epsilon."""
    actions = ["w", "g", "i1", "i2"]
    greedy_agent = QLearningAgent(["B2"], actions, seed=7, epsilon=0.0)
    rng_state_before = greedy_agent._rng.getstate()
    assert [greedy_agent.select_action("B2") for _ in range(20)] == ["w"] * 20
    assert greedy_agent._rng.getstate() == rng_state_before  # no randomness used

    explorative = QLearningAgent(["B2"], actions, seed=7, epsilon=1.0)
    drawn = {explorative.select_action("B2") for _ in range(100)}
    assert drawn == set(actions), drawn

    first = QLearningAgent(["B2"], actions, seed=123, epsilon=0.3)
    second = QLearningAgent(["B2"], actions, seed=123, epsilon=0.3)
    sequence_a = [first.select_action("B2") for _ in range(10)]
    sequence_b = [second.select_action("B2") for _ in range(10)]
    assert sequence_a == sequence_b
    # a different seed gives a different exploration sequence in practice
    third = QLearningAgent(["B2"], actions, seed=124, epsilon=0.3)
    assert [third.select_action("B2") for _ in range(10)] != sequence_a

    # fixed scheme: no helper may decay epsilon implicitly
    fixed = QLearningAgent(["B2"], actions, seed=5, epsilon=0.3)
    fixed.select_action("B2")
    fixed.get_policy("B2")
    fixed.update("B2", "w", 1.0, "B2", False)
    fixed.learn([[("B2", "w", 1.0, "B2", True)]])
    assert abs(fixed.epsilon - 0.3) < 1e-15

    # decaying scheme: applied at episode end only, with a lower bound
    decaying = QLearningAgent(["B2"], actions, seed=5, epsilon=0.3)
    new_epsilon = decaying.decay_epsilon()
    assert abs(new_epsilon - 0.2985) < 1e-12
    assert abs(decaying.epsilon - new_epsilon) < 1e-15
    previous = decaying.epsilon
    for _ in range(500):
        current = decaying.decay_epsilon()
        assert current <= previous + 1e-15
        assert current >= decaying.epsilon_min - 1e-15
        previous = current
    assert abs(decaying.epsilon - decaying.epsilon_min) < 1e-15
    # floor is enforced exactly, not asymptotically
    decaying.epsilon = 0.0502
    assert abs(decaying.decay_epsilon() - 0.05) < 1e-15


def _sanity_check_output():
    result = subprocess.run(
        [sys.executable, "-B", "-u", "assignment3/sanity_check.py"],
        cwd=PROJECT_ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    return result.stdout


def test_public_interface():
    """Both protocol branches must load and behave (overall PASS at this stage)."""
    output = _sanity_check_output()
    assert "ModelBasedAgent interface works" in output, output
    assert "QLearningAgent interface works" in output, output
    assert "PASS (interfaces OK)" in output, output


def main():
    checks = [
        test_update_targets,
        test_learn_is_single_in_order_pass,
        test_ties_incremental_and_b1_origin,
        test_online_helpers,
    ]
    for check in checks:
        check()
        print(f"  [OK  ] {check.__name__}")

    output = _sanity_check_output()
    test_public_interface()
    print("  [OK  ] test_public_interface")
    print("  --- sanity_check.py output ---")
    for line in output.strip().splitlines():
        print(f"  {line}")


if __name__ == "__main__":
    main()
