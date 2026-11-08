#!/usr/bin/env python3
"""Directed checks for Part A (``assignment3/model_based.py``).

They follow PLAN Phase 2 "Validation and Acceptance": model statistics,
synchronous sweep, terminal boundary, stopping/ties, public interface.
Every expected value below is hand-computed, not produced by the agent itself.

The test lives in ``assignment3/test/``; the agent module is one level up in
``assignment3/`` and the course checker must run from the project root (the
directory that contains ``assignment3/``).

Run as a script:   python -B assignment3/test/test_model_based.py
Or with pytest:    python -B -m pytest assignment3/test/test_model_based.py -q
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))          # .../assignment3/test
ASSIGNMENT_DIR = os.path.dirname(HERE)                     # .../assignment3
PROJECT_ROOT = os.path.dirname(ASSIGNMENT_DIR)             # contains assignment3/
if ASSIGNMENT_DIR not in sys.path:
    sys.path.insert(0, ASSIGNMENT_DIR)

from model_based import ModelBasedAgent


def test_model_statistics():
    """Counting normalisation, reward sample mean, unvisited (uniform, 0.0)."""
    states = ["B1", "B2", "B3"]
    actions = ["w", "g"]
    episodes = [[
        ("B2", "w", 1.0, "B3", False),
        ("B3", "g", -0.5, "B2", False),
        ("B2", "w", 3.0, "B3", False),
    ]]
    agent = ModelBasedAgent(states, actions, gamma=0.9)
    agent.learn_model(episodes)

    transition = agent.get_transition("B2", "w")
    assert set(transition) == set(states), transition
    assert abs(sum(transition.values()) - 1.0) < 1e-12, transition
    assert abs(transition["B3"] - 1.0) < 1e-12, transition
    # rewards are used as given: (1.0 + 3.0) / 2
    assert isinstance(agent.get_reward("B2", "w"), float)
    assert abs(agent.get_reward("B2", "w") - 2.0) < 1e-12
    assert abs(agent.get_reward("B3", "g") + 0.5) < 1e-12

    # unvisited (s, a): uniform over the three declared states, reward 0.0
    unseen = agent.get_transition("B1", "w")
    assert set(unseen) == set(states), unseen
    assert all(abs(p - 1.0 / 3.0) < 1e-12 for p in unseen.values()), unseen
    assert abs(sum(unseen.values()) - 1.0) < 1e-12, unseen
    assert agent.get_reward("B1", "w") == 0.0
    assert isinstance(agent.get_reward("B1", "w"), float)

    # learn_model rebuilds instead of accumulating: means must stay unchanged
    agent.learn_model(episodes)
    assert abs(agent.get_reward("B2", "w") - 2.0) < 1e-12
    assert abs(agent.get_transition("B2", "w")["B3"] - 1.0) < 1e-12


def test_synchronous_sweep():
    """One sweep must use the OLD values of every state (not in-place updates)."""
    states = ["B3", "B2"]          # B3 is visited first on purpose
    actions = ["w"]
    episodes = [[
        ("B3", "w", 1.0, "B3", False),   # Q(B3) = 1 + 0.5 * V(B3)
        ("B2", "w", 0.0, "B3", False),   # Q(B2) = 0 + 0.5 * V(B3)
    ]]
    agent = ModelBasedAgent(states, actions, gamma=0.5)
    agent.learn_model(episodes)

    agent.run_value_iteration(theta=0.0, max_iterations=1)
    assert agent.iterations == 1
    assert abs(agent.get_value("B3") - 1.0) < 1e-12   # 1 + 0.5 * 0
    # in-place updating would already see V(B3)=1.0 here and give 0.5
    assert abs(agent.get_value("B2") - 0.0) < 1e-12
    assert agent.get_policy("B2") == "w"

    # second sweep uses the first sweep's values: V(B3)=1.5, V(B2)=0.5
    agent.run_value_iteration(theta=0.0, max_iterations=2)
    assert agent.iterations == 2
    assert abs(agent.get_value("B3") - 1.5) < 1e-12   # 1 + 0.5 * 1
    assert abs(agent.get_value("B2") - 0.5) < 1e-12   # 0 + 0.5 * 1


def test_terminal_boundary():
    """Entering B1 keeps reward but adds no future value; B1 itself is learnable."""
    states = ["B1", "B2", "B3"]
    actions = ["w"]
    episodes = [[
        ("B2", "w", -10.0, "B1", True),    # terminal transition into B1
        ("B1", "w", -1.0, "B2", False),    # B1 returned by reset(): still a decision state
        ("B3", "w", 5.0, "B3", True),      # done=True from the 200-step limit only
    ]]
    agent = ModelBasedAgent(states, actions, gamma=0.5)
    agent.learn_model(episodes)

    assert abs(agent.get_transition("B2", "w")["B1"] - 1.0) < 1e-12
    assert abs(agent.get_reward("B2", "w") + 10.0) < 1e-12

    agent.run_value_iteration(theta=0.0, max_iterations=1)
    assert abs(agent.get_value("B2") + 10.0) < 1e-12   # no bootstrap through B1
    assert abs(agent.get_value("B1") + 1.0) < 1e-12    # -1 + 0.5 * 0
    assert abs(agent.get_value("B3") - 5.0) < 1e-12    # timeout keeps the future term

    agent.run_value_iteration(theta=0.0, max_iterations=2)
    assert abs(agent.get_value("B2") + 10.0) < 1e-12   # stays masked
    assert abs(agent.get_value("B1") + 6.0) < 1e-12    # -1 + 0.5 * (-10)
    assert abs(agent.get_value("B3") - 7.5) < 1e-12    # 5 + 0.5 * 5
    assert agent.get_policy("B1") == "w"


def test_stopping_and_ties():
    """max_iterations is honoured, convergence is reported, ties pick the first action."""
    states = ["B2"]
    actions = ["w", "g", "i1", "i2"]
    episodes = [[
        ("B2", "w", 1.0, "B2", False),
        ("B2", "g", 1.0, "B2", False),
    ]]
    agent = ModelBasedAgent(states, actions, gamma=0.5)
    agent.learn_model(episodes)

    agent.run_value_iteration(theta=0.0, max_iterations=3)
    assert agent.iterations == 3
    assert agent.converged is False
    assert abs(agent.get_value("B2") - 1.75) < 1e-12   # 1, 1.5, 1.75
    assert agent.get_policy("B2") == "w"               # Q(w) == Q(g) -> first action

    agent.run_value_iteration(theta=1e-12, max_iterations=200)
    assert agent.converged is True
    assert agent.iterations < 200
    assert abs(agent.get_value("B2") - 2.0) < 1e-9     # geometric limit 1/(1-0.5)
    assert agent.get_policy("B2") == "w"


def _sanity_check_output():
    result = subprocess.run(
        [sys.executable, "-B", "-u", "assignment3/sanity_check.py"],
        cwd=PROJECT_ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    return result.stdout


def test_public_interface():
    """The course checker must accept the Part A branch (no error before Part B)."""
    output = _sanity_check_output()
    assert "ModelBasedAgent interface works" in output, output
    part_a_output = output.split("== sanity_check: assignment3/q_learning.py ==")[0]
    assert "[ERR ]" not in part_a_output, output


def main():
    checks = [
        test_model_statistics,
        test_synchronous_sweep,
        test_terminal_boundary,
        test_stopping_and_ties,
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
    part_a_ok = "ModelBasedAgent interface works" in output
    overall_ok = "PASS (interfaces OK)" in output
    print(f"  Part A branch: {'PASS' if part_a_ok else 'FAIL'}; "
          f"overall: {'PASS' if overall_ok else 'FAIL (Part B not implemented yet, expected)'}")


if __name__ == "__main__":
    main()
