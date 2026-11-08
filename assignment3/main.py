#!/usr/bin/env python3
"""BME1322 Assignment 3 - experiment entry point (Phase 4).

Run from the project root:  python -B assignment3/main.py

Everything is produced here: the shared offline dataset (rebuilt from the course
helper, never stored), the Part A ablation, the Part B main run, the policy
comparison, the online exploration curves, ``figures/*.png`` and
``assignment3/results.json``.  Algorithms come from the reviewed
``model_based.py`` / ``q_learning.py``; this file only orchestrates.

Output paths are resolved from this file, so the working directory does not
matter.  Third-party dependencies: numpy, matplotlib (see requirements.txt).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))          # .../assignment3
PROJECT_ROOT = os.path.dirname(HERE)                       # contains assignment3/
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import matplotlib
matplotlib.use("Agg")                                      # headless rendering
import matplotlib.pyplot as plt

import glucose_env
from glucose_env import GlucoseEnv, collect_random_episodes
from model_based import ModelBasedAgent
from q_learning import QLearningAgent

FIGURES_DIR = os.path.join(HERE, "figures")
RESULTS_PATH = os.path.join(HERE, "results.json")

STATES = list(glucose_env.STATE_NAMES)
ACTIONS = list(glucose_env.ACTION_NAMES)
TARGET_STATE = "B3"
TERMINAL_STATE = "B1"

CONFIG = {
    # shared offline dataset (course helper, rebuilt on every run)
    "dataset": {"n_episodes": 2000, "seed": 2026},
    "gamma": 0.9,
    "part_a": {
        "value_iteration": {"theta": 1e-4, "max_iterations": 1000},
        "ablation_budgets": [500, 1000, 2000],
    },
    "part_b": {"alpha": 0.5, "seed": 0},
    # offline policy evaluation
    "evaluation": {"n_trajectories": 500, "seed_start": 10000},
    # online epsilon-greedy experiment
    "online": {
        "n_episodes": 2000,
        "agent_seeds": [0, 1, 2, 3, 4],
        "epsilon_start": 0.3,
        "epsilon_decay": 0.995,
        "epsilon_min": 0.05,
        "env_seed_base": 20000,
        "env_seed_step": 10000,
        "window": 50,
    },
}


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def build_dataset(config):
    """One shared dataset, used by both Part A and Part B (course helper)."""
    cfg = config["dataset"]
    return collect_random_episodes(n_episodes=cfg["n_episodes"], seed=cfg["seed"])


def count_coverage(episodes):
    """Visit counts of every (s, a) in the given experience (input data only)."""
    counts = {state: {action: 0 for action in ACTIONS} for state in STATES}
    seen_other = 0
    for episode in episodes:
        for state, action, _reward, _next_state, _done in episode:
            if state in counts and action in counts[state]:
                counts[state][action] += 1
            else:
                seen_other += 1
    total = sum(counts[s][a] for s in STATES for a in ACTIONS)
    sparse = sorted(
        ((counts[s][a], s, a) for s in STATES for a in ACTIONS)
    )
    densest = max((counts[s][a], s, a) for s in STATES for a in ACTIONS)
    return {
        "counts": counts,
        "total": total,
        "unexpected_pairs": seen_other,
        "min": {"count": sparse[0][0], "state": sparse[0][1], "action": sparse[0][2]},
        "max": {"count": densest[0], "state": densest[1], "action": densest[2]},
        "pairs_below_100": sum(1 for count, _s, _a in sparse if count < 100),
    }


def episode_length_stats(episodes):
    lengths = [len(episode) for episode in episodes]
    return {
        "n_episodes": len(lengths),
        "min": min(lengths),
        "mean": round(sum(lengths) / len(lengths), 3),
        "max": max(lengths),
    }


# --------------------------------------------------------------------------- #
# offline evaluation
# --------------------------------------------------------------------------- #
def evaluate_policy(policy, env_factory, eval_seeds):
    """Run greedy evaluation trajectories; the policy/agent must stay unchanged.

    Metrics follow PLAN Phase 4: undiscounted mean return, B3 share of all
    transitions (reset state not counted), and B1 terminations over trajectories
    (200-step timeouts are not counted there).
    """
    returns = []
    total_steps = 0
    b3_steps = 0
    b1_terminations = 0
    for seed in eval_seeds:
        env = env_factory(seed)
        state = env.reset()
        done = False
        episode_return = 0.0
        steps = 0
        ended_in_b1 = False
        while not done:
            action = policy(state)
            next_state, reward, done, _info = env.step(action)
            episode_return += float(reward)
            steps += 1
            total_steps += 1
            if next_state == TARGET_STATE:
                b3_steps += 1
            if done and next_state == TERMINAL_STATE:
                ended_in_b1 = True
            state = next_state
            if steps > 10000:                      # safety net, the env caps at 200
                raise RuntimeError("evaluation episode exceeded the step guard")
        returns.append(episode_return)
        if ended_in_b1:
            b1_terminations += 1

    n_trajectories = len(returns)
    return {
        "n_trajectories": n_trajectories,
        "total_steps": total_steps,
        "b3_steps": b3_steps,
        "b1_terminations": b1_terminations,
        "mean_return": round(sum(returns) / n_trajectories, 6) if n_trajectories else 0.0,
        "b3_ratio": round(b3_steps / total_steps, 6) if total_steps else 0.0,
        "b1_termination_rate": round(b1_terminations / n_trajectories, 6) if n_trajectories else 0.0,
    }


def evaluation_seeds(config):
    cfg = config["evaluation"]
    return list(range(cfg["seed_start"], cfg["seed_start"] + cfg["n_trajectories"]))


def make_env(seed):
    return GlucoseEnv(seed=seed)


# --------------------------------------------------------------------------- #
# training wrappers (algorithms live in model_based.py / q_learning.py)
# --------------------------------------------------------------------------- #
def train_part_a(episodes, config):
    agent = ModelBasedAgent(STATES, ACTIONS, gamma=config["gamma"])
    agent.learn_model(episodes)
    value_iteration = config["part_a"]["value_iteration"]
    agent.run_value_iteration(theta=value_iteration["theta"],
                              max_iterations=value_iteration["max_iterations"])
    return agent


def train_part_b(episodes, config):
    cfg = config["part_b"]
    agent = QLearningAgent(STATES, ACTIONS, gamma=config["gamma"],
                           alpha=cfg["alpha"], seed=cfg["seed"])
    agent.learn(episodes)
    return agent


def policy_summary(agent):
    return {state: agent.get_policy(state) for state in STATES}


def values_summary(agent):
    return {state: round(agent.get_value(state), 6) for state in STATES}


def q_table_summary(agent):
    return {state: {action: round(agent.get_q_value(state, action), 6) for action in ACTIONS}
            for state in STATES}


# --------------------------------------------------------------------------- #
# online epsilon-greedy training
# --------------------------------------------------------------------------- #
def run_online(scheme, agent_seed, config):
    """Train one (scheme, seed) pair online; returns per-episode undiscounted returns."""
    cfg = config["online"]
    agent = QLearningAgent(
        STATES, ACTIONS, gamma=config["gamma"], alpha=config["part_b"]["alpha"],
        epsilon=cfg["epsilon_start"], epsilon_decay=cfg["epsilon_decay"],
        epsilon_min=cfg["epsilon_min"], seed=agent_seed,
    )
    env_seed_base = cfg["env_seed_base"] + cfg["env_seed_step"] * agent_seed
    returns = []
    total_steps = 0
    for episode_index in range(cfg["n_episodes"]):
        env = GlucoseEnv(seed=env_seed_base + episode_index)
        state = env.reset()
        done = False
        episode_return = 0.0
        steps = 0
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _info = env.step(action)
            agent.update(state, action, float(reward), next_state, done)
            episode_return += float(reward)
            steps += 1
            total_steps += 1
            state = next_state
            if steps > 10000:                  # safety net, the env caps at 200
                raise RuntimeError("online episode exceeded the step guard")
        returns.append(episode_return)
        if scheme == "decaying":               # exactly once, after the episode
            agent.decay_epsilon()
    return {
        "scheme": scheme,
        "agent_seed": agent_seed,
        "final_epsilon": round(agent.epsilon, 6),
        "total_steps": total_steps,
        "episode_returns": returns,
    }


def sliding_mean(values, window):
    """Complete trailing windows only: length is ``len(values) - window + 1``."""
    if window <= 0 or window > len(values):
        return []
    total = sum(values[:window])
    smoothed = [total / window]
    for index in range(window, len(values)):
        total += values[index] - values[index - window]
        smoothed.append(total / window)
    return smoothed


def aggregate_curves(curves):
    """Element-wise mean and population standard deviation across seeds."""
    n_points = len(curves[0])
    means = []
    stds = []
    for index in range(n_points):
        column = [curve[index] for curve in curves]
        mean = sum(column) / len(column)
        variance = sum((value - mean) ** 2 for value in column) / len(column)
        means.append(mean)
        stds.append(variance ** 0.5)
    return means, stds


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def _set_metric_ylim(axis, values, metric):
    """Keep bar charts readable when a metric is constant (e.g. all zeros)."""
    top = max(values) if values else 0.0
    bottom = min(values) if values else 0.0
    if metric == "mean_return":
        axis.set_ylim(min(0.0, bottom) * 1.1, (top * 1.15) if top > 0 else 1.0)
    elif metric == "b3_ratio":
        axis.set_ylim(0.0, 1.0)
    else:                                   # termination rate
        axis.set_ylim(0.0, max(0.05, top * 1.2))


def plot_coverage(coverage, path):
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    width = 0.8 / len(ACTIONS)
    positions = list(range(len(STATES)))
    for index, action in enumerate(ACTIONS):
        counts = [coverage["counts"][state][action] for state in STATES]
        offsets = [pos - 0.4 + width * (index + 0.5) for pos in positions]
        ax.bar(offsets, counts, width=width, label=action)
    ax.set_xticks(positions)
    ax.set_xticklabels(STATES)
    ax.set_xlabel("State (glucose bin)")
    ax.set_ylabel("Transition count for this (state, action)")
    ax.set_title("Offline dataset coverage: 2000 random-policy episodes (seed 2026)")
    ax.legend(title="Action", fontsize=8, ncol=4)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ablation(ablation, path):
    budgets = sorted(ablation, key=int)
    budgets = [str(budget) for budget in budgets]
    metrics = [
        ("mean_return", "Mean undiscounted return", "return"),
        ("b3_ratio", "Share of transitions in B3", "ratio"),
        ("b1_termination_rate", "B1 termination rate", "rate"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    for axis, (key, title, unit) in zip(axes, metrics):
        values = [ablation[budget]["eval"][key] for budget in budgets]
        axis.bar(budgets, values, color="#4C72B0")
        for position, value in enumerate(values):
            axis.text(position, value, f"{value:.3f}", ha="center",
                      va="bottom" if value >= 0 else "top", fontsize=8)
        axis.set_title(title)
        axis.set_xlabel("Training episodes (shared dataset prefix)")
        axis.set_ylabel(unit)
        axis.grid(axis="y", alpha=0.3)
        _set_metric_ylim(axis, values, key)
    fig.suptitle("Part A data-size ablation, greedy policy on 500 evaluation trajectories")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_main_comparison(part_a_eval, part_b_eval, path):
    metrics = [
        ("mean_return", "Mean undiscounted return", "return"),
        ("b3_ratio", "Share of transitions in B3", "ratio"),
        ("b1_termination_rate", "B1 termination rate", "rate"),
    ]
    labels = ["Part A (model-based)", "Part B (Q-learning)"]
    colors = ["#4C72B0", "#DD8452"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    for axis, (key, title, unit) in zip(axes, metrics):
        values = [part_a_eval[key], part_b_eval[key]]
        bars = axis.bar(labels, values, color=colors)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}",
                      ha="center", va="bottom" if value >= 0 else "top", fontsize=8)
        axis.set_title(title)
        axis.set_ylabel(unit)
        axis.grid(axis="y", alpha=0.3)
        _set_metric_ylim(axis, values, key)
    fig.suptitle("Part A vs Part B, same 2000-episode budget, 500 evaluation trajectories")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_online(curves, window, path):
    colors = {"fixed": "#4C72B0", "decaying": "#55A868"}
    labels = {"fixed": "fixed epsilon = 0.3", "decaying": "decaying epsilon (0.3 -> 0.05)"}
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for scheme in ("fixed", "decaying"):
        data = curves[scheme]
        episodes = list(range(window, window + len(data["mean"])))
        mean = data["mean"]
        std = data["std"]
        ax.plot(episodes, mean, color=colors[scheme], label=labels[scheme])
        ax.fill_between(episodes,
                        [m - s for m, s in zip(mean, std)],
                        [m + s for m, s in zip(mean, std)],
                        color=colors[scheme], alpha=0.2)
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"Undiscounted return, {window}-episode moving average")
    ax.set_title("Online epsilon-greedy training (5 seeds; band = std across seeds, not a CI)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# comparison and orchestration
# --------------------------------------------------------------------------- #
def compare_policies(policy_a, policy_b):
    """Greedy-action agreement on the non-terminal states B2..B9."""
    compared = [state for state in STATES if state != TERMINAL_STATE]
    states = {}
    agreements = 0
    for state in compared:
        same = policy_a[state] == policy_b[state]
        states[state] = {"part_a": policy_a[state], "part_b": policy_b[state], "agree": same}
        agreements += int(same)
    return {
        "states": states,
        "agreements": agreements,
        "n_states": len(compared),
        "rate": round(agreements / len(compared), 6) if compared else 0.0,
        "disagreements": [state for state in compared if not states[state]["agree"]],
    }


def online_experiments(config):
    """Fixed vs decaying epsilon; identical env seeds are paired across schemes."""
    cfg = config["online"]
    runs = []
    curves = {}
    for scheme in ("fixed", "decaying"):
        per_seed_curves = []
        for agent_seed in cfg["agent_seeds"]:
            run = run_online(scheme, agent_seed, config)
            runs.append({key: run[key] for key in
                         ("scheme", "agent_seed", "final_epsilon", "total_steps")})
            per_seed_curves.append(sliding_mean(run["episode_returns"], cfg["window"]))
        means, stds = aggregate_curves(per_seed_curves)
        curves[scheme] = {
            "episode_start": cfg["window"],
            "mean": [round(value, 6) for value in means],
            "std": [round(value, 6) for value in stds],
        }
    return {"runs": runs, "curves": curves}


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("== dataset ==")
    episodes = build_dataset(CONFIG)
    print("config:", {key: CONFIG[key] for key in ("dataset", "gamma", "part_b")})
    print("episode count:", len(episodes), "length stats:", episode_length_stats(episodes))

    coverage = count_coverage(episodes)
    print("coverage: total", coverage["total"], "| min", coverage["min"],
          "| max", coverage["max"], "| pairs with <100 visits:", coverage["pairs_below_100"])

    eval_seeds = evaluation_seeds(CONFIG)

    print("== Part A ablation ==")
    ablation = {}
    for budget in CONFIG["part_a"]["ablation_budgets"]:
        agent = train_part_a(episodes[:budget], CONFIG)
        metrics = evaluate_policy(agent.get_policy, make_env, eval_seeds)
        ablation[str(budget)] = {
            "episodes": budget,
            "value_iterations": agent.iterations,
            "converged": agent.converged,
            "policy": policy_summary(agent),
            "values": values_summary(agent),
            "eval": metrics,
        }
        print(f"  budget {budget}: iterations={agent.iterations} converged={agent.converged} "
              f"eval={metrics}")

    print("== Part B main ==")
    agent_b = train_part_b(episodes, CONFIG)
    part_b_metrics = evaluate_policy(agent_b.get_policy, make_env, eval_seeds)
    part_b = {"policy": policy_summary(agent_b),
              "q_table": q_table_summary(agent_b),
              "eval": part_b_metrics}
    print("  policy:", part_b["policy"])
    print("  eval:", part_b_metrics)

    comparison = compare_policies(ablation["2000"]["policy"], part_b["policy"])
    print("comparison:", comparison["agreements"], "/", comparison["n_states"],
          "agree; disagreements:", comparison["disagreements"])

    print("== online exploration ==")
    online = online_experiments(CONFIG)
    for run in online["runs"]:
        print("  ", run)
    for scheme, curve in online["curves"].items():
        print(f"  {scheme}: points={len(curve['mean'])} first={curve['mean'][0]:.3f} "
              f"last={curve['mean'][-1]:.3f}")

    print("== figures ==")
    plot_coverage(coverage, os.path.join(FIGURES_DIR, "coverage.png"))
    plot_ablation(ablation, os.path.join(FIGURES_DIR, "part_a_ablation.png"))
    plot_main_comparison(ablation["2000"]["eval"], part_b_metrics,
                         os.path.join(FIGURES_DIR, "part_a_vs_part_b.png"))
    plot_online(online["curves"], CONFIG["online"]["window"],
                os.path.join(FIGURES_DIR, "online_epsilon.png"))

    results = {
        "config": CONFIG,
        "dataset": {"n_episodes": len(episodes),
                    "episode_lengths": episode_length_stats(episodes)},
        "coverage": coverage,
        "part_a": ablation,
        "part_b": part_b,
        "comparison": comparison,
        "online": online,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    print("results written to", RESULTS_PATH)


if __name__ == "__main__":
    main()

