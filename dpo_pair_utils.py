#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Internal helpers for action-aware preference-pair construction.

This module loads rollout JSONL files, removes invalid rollout branches, and
groups candidate Planner actions that share the same planning observation.
The paper-consistent recursive values, chosen/rejected ordering, and sample
weights are computed by ``build_action_aware_dpo_pairs.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_jsonl_paths(paths_spec: str) -> List[Dict[str, Any]]:
    """Load comma-separated JSONL shards without requiring an intermediate merge."""
    paths = [path.strip() for path in str(paths_spec or "").split(",") if path.strip()]
    if not paths:
        raise ValueError("At least one JSONL path is required.")
    rows: List[Dict[str, Any]] = []
    for path in paths:
        rows.extend(load_jsonl(path))
    return rows


def invalid_init_tree_ids(nodes: Sequence[Dict[str, Any]]) -> set[str]:
    """Return whole-problem trees that would have been skipped at rollout time.

    ``--skip_problem_on_invalid_init`` skips an entire problem if *any* INIT
    candidate exhausts Planner parsing retries.  Reproduce that exact policy
    offline by identifying such roots before DPO-state construction.
    """
    return {
        str(node.get("tree_id", ""))
        for node in nodes
        if str(node.get("stage", "")) == "INIT"
        and (
            bool(node.get("fallback", False))
            or not bool(node.get("valid_parse", True))
        )
        and str(node.get("tree_id", ""))
    }


def drop_trees(
    nodes: Sequence[Dict[str, Any]],
    trajectories: Sequence[Dict[str, Any]],
    tree_ids: set[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Remove every artifact consumed by DPO for the specified problems."""
    if not tree_ids:
        return list(nodes), list(trajectories)
    return (
        [node for node in nodes if str(node.get("tree_id", "")) not in tree_ids],
        [trajectory for trajectory in trajectories if str(trajectory.get("tree_id", "")) not in tree_ids],
    )


ADAPTIVE_PARSE_FAILURE_STOP_REASON = "ADAPTIVE_PARSE_FAILED_FINALIZE"


def drop_adaptive_parse_failure_trajectories(
    trajectories: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Drop only branches force-finalized after Adaptive Planner parse failure.

    This deliberately operates on trajectories, not complete trees.  A parent
    action that also has healthy descendants remains trainable, but receives no
    reward contribution from the malformed continuation.
    """
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for trajectory in trajectories:
        has_parse_exhaustion = (
            str(trajectory.get("stop_reason", "")) == ADAPTIVE_PARSE_FAILURE_STOP_REASON
            or any(
                str((step or {}).get("terminal_reason", ""))
                == ADAPTIVE_PARSE_FAILURE_STOP_REASON
                for step in (trajectory.get("steps", []) or [])
            )
        )
        if has_parse_exhaustion:
            dropped.append(trajectory)
        else:
            kept.append(trajectory)
    return kept, dropped


def dump_jsonl(rows: Iterable[Dict[str, Any]], path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def dump_json(value: Dict[str, Any], path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def aggregate(values: Sequence[float], mode: str) -> float:
    if not values:
        return 0.0
    if mode == "max":
        return float(max(values))
    return float(statistics.mean(values))


def stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def collect_trajectory_samples(
    trajectories: List[Dict[str, Any]], args: argparse.Namespace
) -> Dict[str, List[Dict[str, float]]]:
    """Collect terminal task scores for every action's descendant branches."""
    samples: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    for trajectory in trajectories:
        score = as_float(trajectory.get("task_score", 0.0), 0.0)
        for step in trajectory.get("steps", []) or []:
            node_id = str((step or {}).get("node_id", ""))
            if node_id:
                samples[node_id].append({"task_score": float(score)})
    return samples


def action_from_node(
    node: Dict[str, Any],
    samples: Dict[str, List[Dict[str, float]]],
    args: argparse.Namespace,
) -> Optional[Dict[str, Any]]:
    if not bool(node.get("is_trainable_action", False)):
        return None
    if not bool(node.get("valid_parse", True)) or bool(node.get("fallback", False)):
        return None
    if not bool(node.get("source_valid", True)):
        return None
    prompt = str(node.get("prompt", "") or "")
    planner_output = str(node.get("planner_output", "") or "")
    if not prompt or not planner_output:
        return None

    node_id = str(node.get("node_id", ""))
    node_samples = samples.get(node_id, [])
    if not node_samples:
        return None

    task_scores = [sample["task_score"] for sample in node_samples]
    return {
        "node_id": node_id,
        "tree_id": str(node.get("tree_id", "") or ""),
        "dataset": str(node.get("dataset", "") or ""),
        "problem_id": str(node.get("problem_id", "") or ""),
        "problem_index": node.get("problem_index", None),
        "stage": str(node.get("stage", "") or ""),
        "layer_index": as_int(node.get("layer_index", 0), 0),
        "state_signature": str(node.get("state_signature", "") or ""),
        "candidate_index": as_int(node.get("candidate_index", 0), 0),
        "action": str(node.get("action", "") or ""),
        "prompt": prompt,
        "planner_output": planner_output,
        "task_score": aggregate(task_scores, "mean") if task_scores else 0.0,
        "num_descendant_trajectories": len(node_samples),
    }


def state_key(action: Dict[str, Any]) -> Tuple[str, str, str, int, str]:
    return (
        str(action["tree_id"]),
        str(action["state_signature"]),
        str(action["stage"]),
        int(action["layer_index"]),
        str(action["prompt"]),
    )


def build_action_states(
    nodes: List[Dict[str, Any]], trajectories: List[Dict[str, Any]], args: argparse.Namespace
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    samples = collect_trajectory_samples(trajectories, args)
    groups: Dict[Tuple[str, str, str, int, str], List[Dict[str, Any]]] = defaultdict(list)
    filters: Dict[str, int] = defaultdict(int)
    for node in nodes:
        action = action_from_node(node, samples, args)
        if action is None:
            if not bool(node.get("is_trainable_action", False)):
                filters["not_trainable"] += 1
            elif not bool(node.get("valid_parse", True)):
                filters["invalid_parse"] += 1
            elif bool(node.get("fallback", False)):
                filters["fallback"] += 1
            elif not bool(node.get("source_valid", True)):
                filters["invalid_source"] += 1
            else:
                filters["missing_value_or_text"] += 1
            continue
        groups[state_key(action)].append(action)

    states: List[Dict[str, Any]] = []
    for key, actions in groups.items():
        unique_actions: Dict[str, Dict[str, Any]] = {}
        for action in actions:
            previous = unique_actions.get(action["planner_output"])
            if previous is None or action["candidate_index"] < previous["candidate_index"]:
                unique_actions[action["planner_output"]] = action
        deduplicated = sorted(
            unique_actions.values(), key=lambda item: item["candidate_index"]
        )
        first = deduplicated[0]
        states.append({
            "state_id": "stepwise:" + stable_hash("\n".join(map(str, key))),
            "tree_id": first["tree_id"],
            "dataset": first["dataset"],
            "problem_id": first["problem_id"],
            "problem_index": first["problem_index"],
            "stage": first["stage"],
            "layer_index": first["layer_index"],
            "state_signature": first["state_signature"],
            "prompt": first["prompt"],
            "num_actions": len(deduplicated),
            "actions": deduplicated,
        })
    states.sort(key=lambda state: (
        state["dataset"], state["problem_id"], state["layer_index"], state["state_signature"]
    ))
    return states, dict(filters)
