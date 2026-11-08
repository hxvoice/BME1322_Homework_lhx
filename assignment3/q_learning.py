"""BME1322 Assignment 3 - Part B: tabular Q-Learning (model-free).

Protocol v1: the course grader loads ``assignment3/q_learning.py`` and calls
``QLearningAgent(states, actions, gamma, alpha)``.  The agent never estimates
P/R and never reads the simulator's internal tables, true glucose or ``info``.

Offline main task
-----------------
``learn(episodes)`` walks the given experience once, in the given order, and
calls ``update`` for every transition.  No shuffling, replay, action sampling or
environment interaction happens there, and ``epsilon`` is left untouched.

Online exploration (used by the report's extra experiment, Phase 4)
------------------------------------------------------------------
    action = agent.select_action(state)   # epsilon-greedy, agent-owned RNG
    ...
    if decaying_scheme:                   # fixed scheme simply skips this call
        agent.decay_epsilon()             # once per finished episode

``learn`` / ``update`` / ``get_policy`` never decay epsilon implicitly.

Terminal handling
-----------------
Any ``done=True`` - entering B1 *or* the 200-step time limit - gives
``target = reward`` with no bootstrap term, exactly as the course protocol says.
(Part A keeps its own, separately confirmed truncation convention.)
"""

import random
from typing import Dict, List, Optional

#: Terminal state of the provided environment (informational only for Part B:
#: bootstrapping is decided by ``done``, never by the state name).
TERMINAL_STATE = "B1"


class QLearningAgent:
    """Tabular Q-Learning with optional epsilon-greedy online exploration."""

    def __init__(self, states, actions, gamma: float = 0.9, alpha: float = 0.5,
                 epsilon: float = 0.3, epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.05, seed=None):
        self.states: List[str] = list(states)
        self.actions: List[str] = list(actions)
        self.gamma: float = float(gamma)
        self.alpha: float = float(alpha)
        # Online-exploration parameters; the offline main task never uses them.
        self.epsilon: float = float(epsilon)
        self.epsilon_decay: float = float(epsilon_decay)
        self.epsilon_min: float = float(epsilon_min)
        self.seed = seed
        self._rng = random.Random(seed)   # agent-owned RNG, never the env's

        # Q table: state -> {action: value}, initialised to zero.
        self.q_table: Dict[str, Dict[str, float]] = {
            state: {action: 0.0 for action in self.actions} for state in self.states
        }

    # --------------------------- learning --------------------------- #
    def update(self, state, action, reward, next_state, done: bool) -> None:
        """Single tabular update: ``Q(s,a) += alpha * (target - Q(s,a))``.

        ``target = reward + gamma * max_a' Q(s',a')`` unless ``done`` is True,
        in which case ``target = reward``.
        """
        row = self.q_table.get(state)
        if row is None:                    # tolerate states outside the given list
            row = {action_name: 0.0 for action_name in self.actions}
            self.q_table[state] = row
        if action not in row:
            row[action] = 0.0

        if done:
            target = float(reward)
        else:
            target = float(reward) + self.gamma * self._max_q_value(next_state)
        row[action] = row[action] + self.alpha * (target - row[action])

    def learn(self, episodes: list, mode: str = "fixed") -> None:
        """Offline batch learning: one in-order pass over the given episodes.

        ``mode`` is kept only for interface compatibility with the protocol; it
        does not change the processing or the exploration rate.  Existing Q
        values keep being updated (construct a new agent for a fresh run).
        """
        del mode  # accepted for protocol compatibility, intentionally unused
        for episode in episodes:
            for experience in episode:
                self.update(experience[0], experience[1], experience[2],
                            experience[3], experience[4])

    # ---------------------------- queries --------------------------- #
    def _max_q_value(self, state) -> float:
        row = self.q_table.get(state)
        if not row:
            return 0.0
        return max(row.values())

    def get_q_value(self, state, action) -> float:
        """Return the current ``Q(s,a)`` (zero for unseen pairs)."""
        row = self.q_table.get(state)
        if not row:
            return 0.0
        return float(row.get(action, 0.0))

    def get_policy(self, state):
        """Return the greedy action: ``argmax_a Q(s,a)``, first action on ties."""
        if not self.actions:
            return None
        best_action = self.actions[0]
        best_value: Optional[float] = None
        for action in self.actions:
            value = self.get_q_value(state, action)
            if best_value is None or value > best_value:
                best_value = value
                best_action = action
        return best_action

    # ------------------------ online helpers ------------------------ #
    def select_action(self, state):
        """Epsilon-greedy action using the current ``epsilon`` and own RNG."""
        if not self.actions:
            return None
        if self.epsilon > 0.0 and self._rng.random() < self.epsilon:
            return self._rng.choice(self.actions)
        return self.get_policy(state)

    def decay_epsilon(self) -> float:
        """Decay once per finished episode: ``eps = max(min, eps * decay)``."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon
