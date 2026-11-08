"""BME1322 Assignment 3 - Part A: model-based RL (learn P/R, then value iteration).

Protocol v1: the course grader loads ``assignment3/model_based.py`` and calls
``ModelBasedAgent(states, actions, gamma)``.  The agent never reads the
simulator's internal transition/reward tables; the model is estimated purely
from the given ``(state, action, reward, next_state, done)`` experience.

Terminal / truncation convention (project decision, see .ai/PLAN.md Phase 2):
* Entering ``B1`` ends the episode, so transitions *into* B1 keep their
  probability and immediate reward but contribute no future value.
* ``reset()`` may return ``B1``, so B1 is still a normal decision state: its
  outgoing experience, value and policy are learned like any other state.
* A ``done=True`` caused by the 200-step time limit is sampling truncation, not
  a terminal state, unless the next state is B1.
"""

from typing import Dict, List, Optional, Tuple

#: Terminal state of the provided environment (entering it ends the episode).
TERMINAL_STATE = "B1"


class ModelBasedAgent:
    """Counting model + synchronous value iteration over the estimated model."""

    def __init__(self, states, actions, gamma: float = 0.9, seed=None):
        self.states: List[str] = list(states)
        self.actions: List[str] = list(actions)
        self.gamma: float = float(gamma)
        # Kept for protocol compatibility: value iteration needs no sampling.
        self.seed = seed
        # Only mask B1 when the caller actually passes it as a state.
        self.terminal_state: Optional[str] = TERMINAL_STATE if TERMINAL_STATE in self.states else None

        # model: (s, a) -> {next_state: count}
        self._transition_counts: Dict[Tuple[str, str], Dict[str, int]] = {}
        self._reward_sums: Dict[Tuple[str, str], float] = {}
        self._visit_counts: Dict[Tuple[str, str], int] = {}

        # planning results (zero value before the first value iteration)
        self.values: Dict[str, float] = {state: 0.0 for state in self.states}
        self.iterations: int = 0
        self.converged: bool = False

    # ------------------------------ model ------------------------------ #
    def learn_model(self, episodes: list) -> None:
        """Estimate ``P_hat(s'|s,a)`` and ``R_hat(s,a)`` from the given episodes.

        Each call rebuilds the model from scratch, so repeated calls never
        accumulate stale counts.  Unvisited ``(s, a)`` pairs fall back to a
        uniform distribution over ``states`` and a zero reward.
        """
        self._transition_counts = {}
        self._reward_sums = {}
        self._visit_counts = {}

        for episode in episodes:
            for experience in episode:
                state, action, reward, next_state = experience[0], experience[1], experience[2], experience[3]
                key = (state, action)
                self._visit_counts[key] = self._visit_counts.get(key, 0) + 1
                self._reward_sums[key] = self._reward_sums.get(key, 0.0) + float(reward)
                row = self._transition_counts.get(key)
                if row is None:
                    row = {}
                    self._transition_counts[key] = row
                row[next_state] = row.get(next_state, 0) + 1

        # Planning results belong to the previous model, so drop them.
        self.values = {state: 0.0 for state in self.states}
        self.iterations = 0
        self.converged = False

    def get_transition(self, state, action) -> Dict[str, float]:
        """Return ``{next_state: probability}`` covering every state in ``states``."""
        key = (state, action)
        count = self._visit_counts.get(key, 0)
        row = self._transition_counts.get(key) or {}
        if count <= 0:
            probability = 1.0 / len(self.states) if self.states else 0.0
            return {next_state: probability for next_state in self.states}
        # Normalise over the declared states only, so the dictionary always sums to 1.
        seen_in_states = sum(row.get(next_state, 0) for next_state in self.states)
        if seen_in_states <= 0:
            probability = 1.0 / len(self.states) if self.states else 0.0
            return {next_state: probability for next_state in self.states}
        return {next_state: row.get(next_state, 0) / seen_in_states for next_state in self.states}

    def get_reward(self, state, action) -> float:
        """Return ``R_hat(s,a)`` as the sample mean of the observed rewards."""
        key = (state, action)
        count = self._visit_counts.get(key, 0)
        if count <= 0:
            return 0.0
        return float(self._reward_sums.get(key, 0.0) / count)

    # ---------------------------- planning ----------------------------- #
    def _q_value(self, state, action, values: Dict[str, float]) -> float:
        """``Q(s,a) = R_hat(s,a) + gamma * sum_{s' != B1} P_hat(s'|s,a) * V(s')``."""
        future = 0.0
        for next_state, probability in self.get_transition(state, action).items():
            if probability == 0.0 or next_state == self.terminal_state:
                continue
            future += probability * values.get(next_state, 0.0)
        return self.get_reward(state, action) + self.gamma * future

    def run_value_iteration(self, theta: float = 1e-4, max_iterations: int = 1000) -> None:
        """Synchronous value iteration starting from ``V = 0`` for every state."""
        values: Dict[str, float] = {state: 0.0 for state in self.states}
        iterations = 0
        converged = False

        while iterations < max_iterations:
            new_values: Dict[str, float] = {}
            delta = 0.0
            for state in self.states:
                best_value: Optional[float] = None
                for action in self.actions:
                    q_value = self._q_value(state, action, values)
                    if best_value is None or q_value > best_value:
                        best_value = q_value
                if best_value is None:  # no action at all: keep the old value
                    best_value = values.get(state, 0.0)
                new_values[state] = best_value
                delta = max(delta, abs(best_value - values.get(state, 0.0)))
            values = new_values  # wholesale replacement -> synchronous sweep
            iterations += 1
            if delta < theta:
                converged = True
                break

        self.values = values
        self.iterations = iterations
        self.converged = converged

    # ------------------------------ values ----------------------------- #
    def get_value(self, state) -> float:
        """Return the value of ``state`` from the last value iteration."""
        return float(self.values.get(state, 0.0))

    def get_policy(self, state):
        """Return ``argmax_a Q(s,a)`` under the final values (ties: first action)."""
        if not self.actions:
            return None
        best_action = self.actions[0]
        best_value: Optional[float] = None
        for action in self.actions:
            q_value = self._q_value(state, action, self.values)
            if best_value is None or q_value > best_value:
                best_value = q_value
                best_action = action
        return best_action
