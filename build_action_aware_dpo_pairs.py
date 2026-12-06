#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Build action-aware Planner DPO pairs from branch-complete rollout data.

This implementation follows two recursive signals computed from terminal
benchmark scores and the direct cost recorded for each action.

For one root-to-leaf trajectory, let ``r`` be terminal answer quality, ``c_t``
the direct token usage of the action at step ``t``, and
``C_t = token_penalty * c_t`` its weighted direct cost. We compute backward:

    G_t = r                          if t == T
          gamma * G_{t+1}           if t < T

    R_t = r - C_t                    if t == T
          gamma * R_{t+1} - C_t     if t < T

where, by default,

    C_t = token_penalty * c_t.

Thus every step is charged only its own action cost.  Future action costs reach
an earlier step through the recursive return and are discounted by ``gamma``.

Preference policy:

* Different action types (for example EXPAND versus FINALIZE) are ranked by the
  action-level mean discounted task reward ``G`` only.  Cost is excluded to
  avoid a structural bias toward naturally cheap FINALIZE actions.
* The same action type (for example EXPAND versus EXPAND) is ranked directly by
  the action-level mean recursive return ``R``.  There is no preliminary Q
  comparison: reward, delay, and action cost are handled by one return.
* By default, same-action pairs for which both candidates have zero terminal
  reward are dropped, so the model is not trained merely to fail more cheaply.

Values are backed up directly on the rollout tree.  At a terminal node, the
terminal reward initializes ``G`` and ``R``.  At a non-terminal action node,
we first aggregate the values of its IMMEDIATE child actions in the next
planning state, and then apply the recursive equations. With mean aggregation,
every sampled next action receives equal
weight regardless of how many leaves its deeper subtree later produces.  This
avoids the leaf-count bias caused by flattening all descendant trajectories.
"""

from __future__ import annotations

import argparse
import math
import os
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from dpo_pair_utils import (
    ADAPTIVE_PARSE_FAILURE_STOP_REASON,
    aggregate,
    as_float,
    build_action_states,
    drop_adaptive_parse_failure_trajectories,
    drop_trees,
    dump_json,
    dump_jsonl,
    ensure_dir,
    invalid_init_tree_ids,
    load_jsonl_paths,
)


CROSS_ACTION_REASON = "discounted_task_reward"
SAME_ACTION_REASON = "recursive_return"
CROSS_ACTION_PAIR_TYPE = "cross_action_reward"
SAME_ACTION_PAIR_TYPE = "same_action_return"


def action_type(action: Dict[str, Any]) -> str:
    return str(action.get("action", "") or "").strip().upper()


def token_total(value: Any) -> float:
    """Read ``total_tokens`` from a token dict or accept a scalar directly."""
    if isinstance(value, dict):
        return as_float(value.get("total_tokens", 0.0), 0.0)
    return as_float(value, 0.0)


def trajectory_terminal_reward(trajectory: Dict[str, Any]) -> float:
    """Return terminal reward before temporal discounting and action cost."""
    return as_float(trajectory.get("task_score", 0.0), 0.0)


def step_direct_tokens(step: Dict[str, Any]) -> float:
    """Return the direct token cost recorded for one rollout step.

    ``step_tokens`` contains the final valid Planner attempt plus the Worker or
    Generator call directly triggered by the current node.
    """
    field = "step_tokens"
    if field not in step:
        raise KeyError(
            f"Trajectory step {step.get('node_id', '<unknown>')} has no {field!r}."
        )
    tokens = token_total(step.get(field, 0.0))
    if not math.isfinite(tokens) or tokens < 0:
        raise ValueError(
            f"Invalid direct token cost for node {step.get('node_id')}: {tokens!r}"
        )
    return float(tokens)


def step_cost_term(step: Dict[str, Any], args: argparse.Namespace) -> Tuple[float, float]:
    """Return ``(weighted action cost, direct tokens)`` for one step.

    The recursive formula subtracts this step-local term exactly once:

        C_t = lambda * tokens_t.
    """
    tokens = step_direct_tokens(step)
    weighted_cost = float(args.token_penalty) * tokens
    return float(weighted_cost), float(tokens)


def required_descendants(action: Dict[str, Any], args: argparse.Namespace) -> int:
    """Return action-specific minimum rollout evidence."""
    if action_type(action) == "FINALIZE":
        return int(args.min_finalize_descendants)
    return int(args.min_descendants)


def attach_recursive_metrics(
    states: Sequence[Dict[str, Any]],
    trajectories: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Back up G/R on the rollout tree using immediate-child aggregation.

    The tree is reconstructed from consecutive trajectory steps and backed up
    over immediate child actions:

        G(n) = terminal_reward(n),                              terminal
             = gamma * Agg({G(child)}),                         otherwise

        R(n) = terminal_reward(n) - C(n),                       terminal
             = gamma * Agg({R(child)}) - C(n),                  otherwise

    where C(n) is the weighted direct cost of node n and Agg is the mean over
    immediate child actions by default. Recorded suffix fields are not used.
    """
    children_by_node: Dict[str, set[str]] = defaultdict(set)
    direct_tokens_observations: Dict[str, List[float]] = defaultdict(list)
    direct_cost_observations: Dict[str, List[float]] = defaultdict(list)
    terminal_reward_observations: Dict[str, List[float]] = defaultdict(list)
    terminal_trajectory_ids: Dict[str, set[str]] = defaultdict(set)
    observed_node_ids: set[str] = set()

    for trajectory_index, trajectory in enumerate(trajectories):
        steps = list(trajectory.get("steps", []) or [])
        if not steps:
            continue

        trajectory_id = str(
            trajectory.get("trajectory_id", f"trajectory-{trajectory_index}")
        )
        terminal_reward = trajectory_terminal_reward(trajectory)
        previous_node_id: Optional[str] = None

        for step in steps:
            node_id = str(step.get("node_id", "") or "")
            if not node_id:
                raise ValueError(
                    f"Trajectory {trajectory_id!r} contains a step without node_id"
                )
            observed_node_ids.add(node_id)

            if previous_node_id is not None:
                children_by_node[previous_node_id].add(node_id)
            previous_node_id = node_id

            cost_term, direct_tokens = step_cost_term(step, args)
            direct_tokens_observations[node_id].append(float(direct_tokens))
            direct_cost_observations[node_id].append(float(cost_term))

        terminal_node_id = str(steps[-1].get("node_id", "") or "")
        terminal_reward_observations[terminal_node_id].append(float(terminal_reward))
        terminal_trajectory_ids[terminal_node_id].add(trajectory_id)

    def consistent_mean(
        values: Sequence[float], *, node_id: str, field_name: str
    ) -> float:
        if not values:
            raise ValueError(f"Node {node_id!r} has no observations for {field_name}")
        low = min(values)
        high = max(values)
        if high - low > 1e-6:
            raise ValueError(
                f"Inconsistent {field_name} for node {node_id!r}: "
                f"min={low}, max={high}"
            )
        return float(sum(values) / len(values))

    direct_tokens_by_node = {
        node_id: consistent_mean(values, node_id=node_id, field_name="direct tokens")
        for node_id, values in direct_tokens_observations.items()
    }
    direct_cost_by_node = {
        node_id: consistent_mean(values, node_id=node_id, field_name="direct cost")
        for node_id, values in direct_cost_observations.items()
    }

    backup_mode = "mean"
    cache: Dict[str, Dict[str, Any]] = {}
    visiting: set[str] = set()

    def backup(node_id: str) -> Optional[Dict[str, Any]]:
        if node_id in cache:
            return cache[node_id]
        if node_id in visiting:
            raise ValueError(f"Cycle detected in rollout tree at node {node_id!r}")
        if node_id not in direct_cost_by_node:
            return None

        visiting.add(node_id)
        child_ids = sorted(children_by_node.get(node_id, set()))
        child_metrics = [backup(child_id) for child_id in child_ids]
        child_metrics = [item for item in child_metrics if item is not None]
        cost_term = float(direct_cost_by_node[node_id])
        direct_tokens = float(direct_tokens_by_node[node_id])

        terminal_rewards = terminal_reward_observations.get(node_id, [])
        if terminal_rewards:
            if child_metrics:
                raise ValueError(
                    f"Node {node_id!r} is both terminal and has valid children"
                )
            raw_reward = float(sum(terminal_rewards) / len(terminal_rewards))
            metric = {
                "discounted_task_reward": raw_reward,
                "recursive_return": raw_reward - cost_term,
                "mean_terminal_reward": raw_reward,
                "direct_action_tokens": direct_tokens,
                "direct_action_cost_term": cost_term,
                "mean_remaining_steps": 0.0,
                "recursive_num_children": 0,
                "recursive_num_leaf_trajectories": len(
                    terminal_trajectory_ids.get(node_id, set())
                ) or len(terminal_rewards),
                "recursive_subtree_depth": 0,
            }
        elif child_metrics:
            child_g = [float(item["discounted_task_reward"]) for item in child_metrics]
            child_r = [float(item["recursive_return"]) for item in child_metrics]
            child_q = [float(item["mean_terminal_reward"]) for item in child_metrics]
            child_steps = [float(item["mean_remaining_steps"]) for item in child_metrics]

            metric = {
                "discounted_task_reward": float(args.gamma)
                * float(aggregate(child_g, backup_mode)),
                "recursive_return": float(args.gamma)
                * float(aggregate(child_r, backup_mode))
                - cost_term,
                # Undiscounted task quality is backed up with the same
                # immediate-child aggregation, preventing leaf-count bias in
                # the quality-reversal diagnostic as well.
                "mean_terminal_reward": float(aggregate(child_q, backup_mode)),
                "direct_action_tokens": direct_tokens,
                "direct_action_cost_term": cost_term,
                "mean_remaining_steps": 1.0
                + float(aggregate(child_steps, backup_mode)),
                "recursive_num_children": len(child_metrics),
                "recursive_num_leaf_trajectories": sum(
                    int(item["recursive_num_leaf_trajectories"])
                    for item in child_metrics
                ),
                "recursive_subtree_depth": 1
                + max(int(item["recursive_subtree_depth"]) for item in child_metrics),
            }
        else:
            visiting.remove(node_id)
            return None

        visiting.remove(node_id)
        cache[node_id] = metric
        return metric

    for node_id in sorted(observed_node_ids):
        backup(node_id)

    attached_actions = 0
    missing_actions = 0
    for state in states:
        for action in list(state.get("actions", []) or []):
            node_id = str(action.get("node_id", "") or "")
            metric = cache.get(node_id)
            action["recursive_metric_aggregation"] = (
                f"immediate_child_{backup_mode}"
            )

            if metric is None:
                missing_actions += 1
                action["discounted_task_reward"] = None
                action["recursive_return"] = None
                action["mean_terminal_reward"] = None
                action["direct_action_tokens"] = None
                action["direct_action_cost_term"] = None
                action["mean_remaining_steps"] = None
                action["recursive_num_children"] = 0
                action["recursive_num_leaf_trajectories"] = 0
                action["recursive_num_trajectories"] = 0
                action["recursive_subtree_depth"] = None
                continue

            attached_actions += 1
            for key, value in metric.items():
                action[key] = value
            # Compatibility with the existing evidence filter and output
            # schema.  This is a leaf-count only; it no longer controls value
            # weighting.
            action["recursive_num_trajectories"] = int(
                metric["recursive_num_leaf_trajectories"]
            )

    return {
        "backup_mode": backup_mode,
        "num_observed_nodes": len(observed_node_ids),
        "num_backed_up_nodes": len(cache),
        "num_attached_actions": attached_actions,
        "num_missing_actions": missing_actions,
        "num_tree_edges": sum(len(items) for items in children_by_node.values()),
        "aggregation_semantics": (
            "aggregate immediate child actions recursively; descendant leaf "
            "counts are evidence only and do not weight values"
        ),
    }

def action_has_enough_evidence(
    action: Dict[str, Any], args: argparse.Namespace
) -> bool:
    count = int(action.get("recursive_num_trajectories", 0) or 0)
    return count >= required_descendants(action, args)


def compare_action_pair(
    action_a: Dict[str, Any],
    action_b: Dict[str, Any],
    args: argparse.Namespace,
) -> Optional[Dict[str, Any]]:
    """Construct one directed preference under the discussed policy.

    * Cross-action: compare G only.
    * Same-action: compare R only, without a prior Q comparison.
    """
    if not action_has_enough_evidence(action_a, args):
        return None
    if not action_has_enough_evidence(action_b, args):
        return None

    same_type = action_type(action_a) == action_type(action_b)

    if same_type:
        raw_reward_a = as_float(action_a.get("mean_terminal_reward"), 0.0)
        raw_reward_b = as_float(action_b.get("mean_terminal_reward"), 0.0)
        if (
            bool(args.drop_both_zero_reward_same_action)
            and raw_reward_a <= float(args.zero_reward_tolerance)
            and raw_reward_b <= float(args.zero_reward_tolerance)
        ):
            return None

        signal_name = "recursive_return"
        signal_a = as_float(action_a.get(signal_name), float("nan"))
        signal_b = as_float(action_b.get(signal_name), float("nan"))
        margin_threshold = float(args.same_action_margin)
        pair_type = SAME_ACTION_PAIR_TYPE
        pair_reason = SAME_ACTION_REASON
        max_weight = float(args.max_same_action_weight)
    else:
        signal_name = "discounted_task_reward"
        signal_a = as_float(action_a.get(signal_name), float("nan"))
        signal_b = as_float(action_b.get(signal_name), float("nan"))
        margin_threshold = float(args.cross_action_margin)
        pair_type = CROSS_ACTION_PAIR_TYPE
        pair_reason = CROSS_ACTION_REASON
        max_weight = float(args.max_cross_action_weight)

    if not math.isfinite(signal_a) or not math.isfinite(signal_b):
        return None

    signed_gap = float(signal_a) - float(signal_b)
    absolute_gap = abs(signed_gap)
    if absolute_gap <= margin_threshold:
        return None

    if signed_gap > 0:
        chosen, rejected = action_a, action_b
        chosen_signal, rejected_signal = signal_a, signal_b
    else:
        chosen, rejected = action_b, action_a
        chosen_signal, rejected_signal = signal_b, signal_a

    return {
        "chosen": chosen,
        "rejected": rejected,
        "pair_reason": pair_reason,
        "pair_type": pair_type,
        "same_action_type": bool(same_type),
        "comparison_signal": signal_name,
        "chosen_signal": float(chosen_signal),
        "rejected_signal": float(rejected_signal),
        "preference_margin": float(absolute_gap),
        "sample_weight": min(float(absolute_gap), max_weight),
    }


def decision_sort_key(decision: Dict[str, Any]) -> Tuple[float, float, str, str]:
    chosen = decision["chosen"]
    rejected = decision["rejected"]
    return (
        -float(decision["sample_weight"]),
        -float(decision["preference_margin"]),
        str(chosen.get("planner_output", "")),
        str(rejected.get("planner_output", "")),
    )


def select_state_decisions(
    decisions: Sequence[Dict[str, Any]], args: argparse.Namespace
) -> List[Dict[str, Any]]:
    """Protect one structural cross-action pair and one same-action pair."""
    cross = sorted(
        (item for item in decisions if item["pair_type"] == CROSS_ACTION_PAIR_TYPE),
        key=decision_sort_key,
    )
    same = sorted(
        (item for item in decisions if item["pair_type"] == SAME_ACTION_PAIR_TYPE),
        key=decision_sort_key,
    )

    cap = int(args.max_pairs_per_state)
    if cap <= 0:
        cap = 2

    selected: List[Dict[str, Any]] = []
    if cross:
        selected.append(cross[0])
        if cap > 1 and same:
            selected.append(same[0])
    else:
        selected.extend(same[:cap])

    # Do not re-sort before truncation: when cap==1, this guarantees that the
    # scarce cross-action structural signal survives.
    return selected[:cap]


def pair_row(
    state: Dict[str, Any], decision: Dict[str, Any]
) -> Dict[str, Any]:
    chosen = decision["chosen"]
    rejected = decision["rejected"]
    margin = float(decision["preference_margin"])

    return {
        "dataset": state["dataset"],
        "problem_id": state["problem_id"],
        "problem_index": state["problem_index"],
        "tree_id": state["tree_id"],
        "stage": state["stage"],
        "layer_index": state["layer_index"],
        "state_signature": state["state_signature"],
        "state_id": state["state_id"],
        "prompt": state["prompt"],
        "chosen": chosen["planner_output"],
        "rejected": rejected["planner_output"],
        # Trainer compatibility: these fields encode the actual preference
        # margin, not a rollout diagnostic scalar.
        "chosen_score": margin,
        "rejected_score": 0.0,
        "delta_v": margin,
        "sample_weight": float(decision["sample_weight"]),
        "preference_margin": margin,
        "pair_reason": decision["pair_reason"],
        "pair_type": decision["pair_type"],
        "same_action_type": bool(decision["same_action_type"]),
        "comparison_signal": decision["comparison_signal"],
        "chosen_signal": float(decision["chosen_signal"]),
        "rejected_signal": float(decision["rejected_signal"]),
        "chosen_action": action_type(chosen),
        "rejected_action": action_type(rejected),
        "chosen_task_score": as_float(chosen.get("task_score", 0.0), 0.0),
        "rejected_task_score": as_float(rejected.get("task_score", 0.0), 0.0),
        "chosen_mean_terminal_reward": chosen.get("mean_terminal_reward"),
        "rejected_mean_terminal_reward": rejected.get("mean_terminal_reward"),
        "chosen_discounted_task_reward": chosen.get("discounted_task_reward"),
        "rejected_discounted_task_reward": rejected.get("discounted_task_reward"),
        "chosen_recursive_return": chosen.get("recursive_return"),
        "rejected_recursive_return": rejected.get("recursive_return"),
        "chosen_direct_action_tokens": chosen.get("direct_action_tokens"),
        "rejected_direct_action_tokens": rejected.get("direct_action_tokens"),
        "chosen_direct_action_cost_term": chosen.get("direct_action_cost_term"),
        "rejected_direct_action_cost_term": rejected.get("direct_action_cost_term"),
        "chosen_mean_remaining_steps": chosen.get("mean_remaining_steps"),
        "rejected_mean_remaining_steps": rejected.get("mean_remaining_steps"),
        "chosen_num_descendant_trajectories": chosen.get("recursive_num_trajectories"),
        "rejected_num_descendant_trajectories": rejected.get("recursive_num_trajectories"),
        "chosen_node_id": chosen.get("node_id"),
        "rejected_node_id": rejected.get("node_id"),
    }


def problem_pair_priority(row: Dict[str, Any]) -> int:
    if str(row.get("pair_type")) == CROSS_ACTION_PAIR_TYPE:
        return 0
    if str(row.get("pair_type")) == SAME_ACTION_PAIR_TYPE:
        return 1
    return 2


def cap_pairs_per_problem(
    rows: Sequence[Dict[str, Any]], args: argparse.Namespace
) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (str(row.get("dataset", "")), str(row.get("problem_id", "")))
        grouped[key].append(row)

    capped: List[Dict[str, Any]] = []
    for problem_rows in grouped.values():
        problem_rows.sort(
            key=lambda row: (
                problem_pair_priority(row),
                -float(row["sample_weight"]),
                -float(row["preference_margin"]),
                str(row["state_id"]),
                str(row["chosen_node_id"]),
                str(row["rejected_node_id"]),
            )
        )
        if int(args.max_pairs_per_problem) > 0:
            problem_rows = problem_rows[: int(args.max_pairs_per_problem)]
        capped.extend(problem_rows)
    return capped


def build_pairs(
    states: Sequence[Dict[str, Any]], args: argparse.Namespace
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for state in states:
        actions = list(state.get("actions", []) or [])
        decisions: List[Dict[str, Any]] = []
        for first in range(len(actions)):
            for second in range(first + 1, len(actions)):
                decision = compare_action_pair(actions[first], actions[second], args)
                if decision is not None:
                    decisions.append(decision)
        rows.extend(
            pair_row(state, decision)
            for decision in select_state_decisions(decisions, args)
        )

    rows = cap_pairs_per_problem(rows, args)
    rows.sort(
        key=lambda row: (
            row["dataset"],
            row["problem_id"],
            row["state_signature"],
            row["pair_type"],
            -float(row["sample_weight"]),
        )
    )
    return rows


def validate_emitted_pairs(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Fail fast if a pair direction conflicts with its designated signal."""
    counts = Counter()
    for index, row in enumerate(rows):
        chosen_signal = as_float(row.get("chosen_signal"), float("nan"))
        rejected_signal = as_float(row.get("rejected_signal"), float("nan"))
        if not math.isfinite(chosen_signal) or not math.isfinite(rejected_signal):
            raise ValueError(f"Non-finite signal at emitted row {index}")
        if not chosen_signal > rejected_signal:
            raise ValueError(
                f"Wrong preference direction at row {index}: "
                f"chosen={chosen_signal}, rejected={rejected_signal}"
            )

        pair_type = str(row.get("pair_type", ""))
        same_action = str(row.get("chosen_action")) == str(row.get("rejected_action"))
        if pair_type == CROSS_ACTION_PAIR_TYPE:
            if same_action:
                raise ValueError(f"Cross-action pair is same-action at row {index}")
            if str(row.get("comparison_signal")) != "discounted_task_reward":
                raise ValueError(f"Cross-action pair uses wrong signal at row {index}")
            counts["cross_action_direction_ok"] += 1
        elif pair_type == SAME_ACTION_PAIR_TYPE:
            if not same_action:
                raise ValueError(f"Same-action pair is cross-action at row {index}")
            if str(row.get("comparison_signal")) != "recursive_return":
                raise ValueError(f"Same-action pair uses wrong signal at row {index}")
            counts["same_action_direction_ok"] += 1
        else:
            raise ValueError(f"Unknown pair type at row {index}: {pair_type!r}")
    return dict(counts)



def analyze_same_action_quality_reversals(
    rows: Sequence[Dict[str, Any]], args: argparse.Namespace
) -> Dict[str, Any]:
    """Measure how often cost-aware R prefers lower task quality.

    A same-action preference can legitimately trade a small amount of task
    quality for much lower cost.  This diagnostic makes that trade-off
    observable instead of silently hiding it.
    """
    tolerance = float(args.quality_reversal_tolerance)
    same_rows = [
        row for row in rows if str(row.get("pair_type", "")) == SAME_ACTION_PAIR_TYPE
    ]

    counts = Counter()
    raw_quality_deltas: List[float] = []
    discounted_reward_deltas: List[float] = []
    direct_cost_deltas: List[float] = []

    for row in same_rows:
        chosen_q = as_float(row.get("chosen_mean_terminal_reward"), float("nan"))
        rejected_q = as_float(row.get("rejected_mean_terminal_reward"), float("nan"))
        chosen_g = as_float(row.get("chosen_discounted_task_reward"), float("nan"))
        rejected_g = as_float(row.get("rejected_discounted_task_reward"), float("nan"))
        chosen_cost = as_float(row.get("chosen_direct_action_cost_term"), float("nan"))
        rejected_cost = as_float(row.get("rejected_direct_action_cost_term"), float("nan"))

        if math.isfinite(chosen_q) and math.isfinite(rejected_q):
            delta_q = chosen_q - rejected_q
            raw_quality_deltas.append(delta_q)
            if delta_q < -tolerance:
                counts["raw_quality_reversal"] += 1
            elif delta_q > tolerance:
                counts["raw_quality_improvement"] += 1
            else:
                counts["raw_quality_tie"] += 1

        if math.isfinite(chosen_g) and math.isfinite(rejected_g):
            delta_g = chosen_g - rejected_g
            discounted_reward_deltas.append(delta_g)
            if delta_g < -tolerance:
                counts["discounted_reward_reversal"] += 1
            elif delta_g > tolerance:
                counts["discounted_reward_improvement"] += 1
            else:
                counts["discounted_reward_tie"] += 1

        if math.isfinite(chosen_cost) and math.isfinite(rejected_cost):
            delta_cost = chosen_cost - rejected_cost
            direct_cost_deltas.append(delta_cost)
            if delta_cost < -tolerance:
                counts["chosen_direct_cost_lower"] += 1
            elif delta_cost > tolerance:
                counts["chosen_direct_cost_higher"] += 1
            else:
                counts["direct_cost_tie"] += 1

    total = len(same_rows)
    reversal_count = int(counts["raw_quality_reversal"])
    reversal_rate = reversal_count / total if total else 0.0
    warning = reversal_rate > float(args.quality_reversal_warning_rate)

    def stats(values: Sequence[float]) -> Dict[str, Optional[float]]:
        if not values:
            return {"mean": None, "min": None, "max": None}
        return {
            "mean": float(sum(values) / len(values)),
            "min": float(min(values)),
            "max": float(max(values)),
        }

    return {
        "num_same_action_pairs": total,
        "raw_quality_reversal_count": reversal_count,
        "raw_quality_reversal_rate": float(reversal_rate),
        "warning_threshold": float(args.quality_reversal_warning_rate),
        "warning": bool(warning),
        "interpretation": (
            "raw_quality_reversal means recursive return R selected a lower "
            "undiscounted task-quality action because delay/cost advantages "
            "outweighed the quality loss"
        ),
        "counts": dict(sorted(counts.items())),
        "chosen_minus_rejected_raw_quality": stats(raw_quality_deltas),
        "chosen_minus_rejected_discounted_reward": stats(
            discounted_reward_deltas
        ),
        "chosen_minus_rejected_direct_cost_term": stats(direct_cost_deltas),
    }

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build action-aware DPO pairs: cross actions use discounted task "
            "reward G; same actions use recursive return R with direct step cost."
        )
    )
    parser.add_argument("--tree_nodes", required=True, help="Comma-separated node JSONL shards.")
    parser.add_argument("--trajectories", required=True, help="Comma-separated trajectory JSONL shards.")
    parser.add_argument(
        "--output_dir",
        default="outputs/preferences",
    )
    parser.add_argument("--epoch", default="0")
    init_filter = parser.add_mutually_exclusive_group()
    init_filter.add_argument(
        "--drop_trees_with_invalid_init",
        dest="drop_trees_with_invalid_init",
        action="store_true",
        help="Exclude complete problem trees with an invalid INIT action (default).",
    )
    init_filter.add_argument(
        "--keep_trees_with_invalid_init",
        dest="drop_trees_with_invalid_init",
        action="store_false",
        help="Retain invalid-INIT trees for diagnostic ablations.",
    )
    parser.set_defaults(drop_trees_with_invalid_init=True)

    adaptive_filter = parser.add_mutually_exclusive_group()
    adaptive_filter.add_argument(
        "--drop_adaptive_parse_failure_trajectories",
        dest="drop_adaptive_parse_failure_trajectories",
        action="store_true",
        help="Drop parse-exhausted trajectories (default).",
    )
    adaptive_filter.add_argument(
        "--keep_adaptive_parse_failure_trajectories",
        dest="drop_adaptive_parse_failure_trajectories",
        action="store_false",
    )
    parser.set_defaults(drop_adaptive_parse_failure_trajectories=True)

    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--token_penalty", type=float, default=1e-5)

    parser.add_argument(
        "--cross_action_margin",
        type=float,
        default=0.05,
        help="Minimum |G_a-G_b| for different action types.",
    )
    parser.add_argument(
        "--same_action_margin",
        type=float,
        default=0.03,
        help="Minimum |R_a-R_b| for the same action type.",
    )
    parser.add_argument("--min_descendants", type=int, default=3)
    parser.add_argument("--min_finalize_descendants", type=int, default=1)

    zero_group = parser.add_mutually_exclusive_group()
    zero_group.add_argument(
        "--drop_both_zero_reward_same_action",
        dest="drop_both_zero_reward_same_action",
        action="store_true",
        help="Drop same-action pairs when both candidates always fail (default).",
    )
    zero_group.add_argument(
        "--keep_both_zero_reward_same_action",
        dest="drop_both_zero_reward_same_action",
        action="store_false",
        help="Allow cheaper-failure same-action supervision.",
    )
    parser.set_defaults(drop_both_zero_reward_same_action=True)
    parser.add_argument("--zero_reward_tolerance", type=float, default=1e-8)
    parser.add_argument(
        "--quality_reversal_tolerance",
        type=float,
        default=1e-8,
        help="Tolerance for diagnosing same-action task-quality reversals.",
    )
    parser.add_argument(
        "--quality_reversal_warning_rate",
        type=float,
        default=0.10,
        help=(
            "Print a warning when the emitted same-action raw-quality reversal "
            "rate exceeds this fraction."
        ),
    )

    parser.add_argument("--max_cross_action_weight", type=float, default=1.0)
    parser.add_argument("--max_same_action_weight", type=float, default=0.5)
    parser.add_argument("--max_pairs_per_state", type=int, default=2)
    parser.add_argument("--max_pairs_per_problem", type=int, default=30)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 < float(args.gamma) <= 1.0:
        raise ValueError("--gamma must be in (0, 1]")

    for name in (
        "token_penalty",
        "cross_action_margin",
        "same_action_margin",
        "zero_reward_tolerance",
        "quality_reversal_tolerance",
        "quality_reversal_warning_rate",
        "max_cross_action_weight",
        "max_same_action_weight",
    ):
        value = float(getattr(args, name))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"--{name} must be finite and non-negative")

    for name in (
        "min_descendants",
        "min_finalize_descendants",
    ):
        if int(getattr(args, name)) < 1:
            raise ValueError(f"--{name} must be >= 1")

    if not 0.0 <= float(args.quality_reversal_warning_rate) <= 1.0:
        raise ValueError("--quality_reversal_warning_rate must be in [0, 1]")

    for name in ("max_pairs_per_state", "max_pairs_per_problem"):
        if int(getattr(args, name)) < 0:
            raise ValueError(f"--{name} must be >= 0")


def main() -> None:
    args = parse_args()
    validate_args(args)

    nodes = load_jsonl_paths(args.tree_nodes)
    trajectories = load_jsonl_paths(args.trajectories)
    loaded_nodes = len(nodes)
    loaded_trajectories = len(trajectories)

    invalid_tree_ids: set[str] = set()
    nodes_after_init_filter = len(nodes)
    trajectories_after_init_filter = len(trajectories)
    if args.drop_trees_with_invalid_init:
        invalid_tree_ids = invalid_init_tree_ids(nodes)
        nodes, trajectories = drop_trees(nodes, trajectories, invalid_tree_ids)
        nodes_after_init_filter = len(nodes)
        trajectories_after_init_filter = len(trajectories)

    dropped_adaptive: List[Dict[str, Any]] = []
    if args.drop_adaptive_parse_failure_trajectories:
        trajectories, dropped_adaptive = drop_adaptive_parse_failure_trajectories(
            trajectories
        )

    states, filtered_nodes = build_action_states(nodes, trajectories, args)
    recursive_backup = attach_recursive_metrics(states, trajectories, args)
    pairs = build_pairs(states, args)
    semantic_validation = validate_emitted_pairs(pairs)
    quality_reversal_analysis = analyze_same_action_quality_reversals(pairs, args)
    ensure_dir(args.output_dir)
    state_path = os.path.join(
        args.output_dir, f"ato_dpo_states-{args.epoch}.jsonl"
    )
    pair_path = os.path.join(
        args.output_dir, f"ato_dpo_pairs-{args.epoch}.jsonl"
    )
    summary_path = os.path.join(
        args.output_dir, f"ato_dpo_summary-{args.epoch}.json"
    )
    dump_jsonl(states, state_path)
    dump_jsonl(pairs, pair_path)

    type_counts = Counter(str(row["pair_type"]) for row in pairs)
    reason_counts = Counter(str(row["pair_reason"]) for row in pairs)
    summary = {
        "mode": "action_aware_recursive_return_tree_backup_v2",
        "tree_nodes": args.tree_nodes,
        "trajectories": args.trajectories,
        "state_path": state_path,
        "pair_path": pair_path,
        "num_loaded_nodes": loaded_nodes,
        "num_loaded_trajectories": loaded_trajectories,
        "num_input_nodes": len(nodes),
        "num_input_trajectories": len(trajectories),
        "num_states": len(states),
        "num_states_with_multiple_actions": sum(
            1 for state in states if int(state.get("num_actions", 0) or 0) > 1
        ),
        "num_pairs": len(pairs),
        "pair_types": dict(sorted(type_counts.items())),
        "pair_reasons": dict(sorted(reason_counts.items())),
        "semantic_validation": semantic_validation,
        "same_action_quality_reversal_analysis": quality_reversal_analysis,
        "recursive_backup": recursive_backup,
        "filtered_nodes": filtered_nodes,
        "invalid_init_filter": {
            "enabled": bool(args.drop_trees_with_invalid_init),
            "dropped_trees": len(invalid_tree_ids),
            "dropped_tree_ids": sorted(invalid_tree_ids),
            "dropped_nodes": loaded_nodes - nodes_after_init_filter,
            "dropped_trajectories": (
                loaded_trajectories - trajectories_after_init_filter
            ),
        },
        "adaptive_parse_failure_filter": {
            "enabled": bool(args.drop_adaptive_parse_failure_trajectories),
            "stop_reason": ADAPTIVE_PARSE_FAILURE_STOP_REASON,
            "dropped_trajectories": len(dropped_adaptive),
        },
        "recursive_signals": {
            "terminal_reward": (
                "task_score"
            ),
            "discounted_task_reward_G": (
                "G_T=r; G_t=gamma*G_{t+1}"
            ),
            "recursive_return_R": (
                "R_T=r-C_T; R_t=gamma*R_{t+1}-C_t"
            ),
            "direct_step_cost_C": (
                "token_penalty*direct_step_tokens"
            ),
            "return_aggregation": (
                "immediate_child_mean_recursive_backup"
            ),
            "gamma": float(args.gamma),
            "token_penalty": float(args.token_penalty),
        },
        "pairing": {
            "cross_action_policy": (
                "compare mean discounted task reward G only"
            ),
            "same_action_policy": (
                "compare recursively backed-up return R directly; no prior Q comparison"
            ),
            "suffix_cost_usage": "none; pair directions use recursive signals",
            "cross_action_margin": float(args.cross_action_margin),
            "same_action_margin": float(args.same_action_margin),
            "min_descendants": int(args.min_descendants),
            "min_finalize_descendants": int(args.min_finalize_descendants),
            "drop_both_zero_reward_same_action": bool(
                args.drop_both_zero_reward_same_action
            ),
            "max_cross_action_weight": float(args.max_cross_action_weight),
            "max_same_action_weight": float(args.max_same_action_weight),
            "max_pairs_per_state": int(args.max_pairs_per_state),
            "max_pairs_per_problem": int(args.max_pairs_per_problem),
            "sample_weight": "min(abs(comparison_signal_gap), type_specific_cap)",
            "state_selection": (
                "protect strongest cross-action pair, then strongest same-action pair"
            ),
        },
    }
    dump_json(summary, summary_path)

    print(
        f"[Done] states={len(states)} pairs={len(pairs)} "
        f"cross={type_counts[CROSS_ACTION_PAIR_TYPE]} "
        f"same={type_counts[SAME_ACTION_PAIR_TYPE]}",
        flush=True,
    )
    print(
        "[Same-action quality reversal] "
        f"{quality_reversal_analysis['raw_quality_reversal_count']}/"
        f"{quality_reversal_analysis['num_same_action_pairs']} "
        f"({quality_reversal_analysis['raw_quality_reversal_rate']:.2%})",
        flush=True,
    )
    if quality_reversal_analysis["warning"]:
        print(
            "[Warning] Same-action raw-quality reversal rate exceeds "
            f"{quality_reversal_analysis['warning_threshold']:.2%}. "
            "Inspect lambda/margins before training.",
            flush=True,
        )
    print(f"[Saved] {pair_path}", flush=True)


if __name__ == "__main__":
    main()
