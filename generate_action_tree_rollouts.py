#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Collect branch-complete Planner rollout data for preference construction.

This runner deliberately reuses the execution primitives from ``infer.py``:
Planner sampling/parsing, Worker execution (including Python tool and code
feedback hooks), final generation, and benchmark evaluation.  The difference
is only in what is recorded. ``infer.py`` records path-level totals, whereas
this file records the direct cost caused by each Planner action and preserves
every root-to-leaf branch. The paper-consistent recursive return is computed
from these direct costs by ``build_action_aware_dpo_pairs.py``.

For every Worker, the primary token fields retain only the *last* model
attempt: the successful repair when repair succeeds, or the final failed
repair attempt when it does not. Earlier attempts are preserved only as audit
metadata; preference construction uses the last-attempt cost.

Outputs (all JSONL except the summary):

* ``stepwise_tree_nodes-<epoch>.jsonl``: one planner action or synthetic
  forced-finalization node, with parent links and its immediate token cost.
* ``stepwise_worker_calls-<epoch>.jsonl``: one compact Worker audit record per
  tree node (tokens, retry/truncation state, and an output hash; never Worker
  text).
* ``stepwise_generator_calls-<epoch>.jsonl``: one final Generator record per
  terminal branch.  It is the sole canonical location for the raw Generator
  output.
* ``stepwise_trajectories-<epoch>.jsonl``: every root-to-leaf path, including
  terminal task score and direct per-action token costs.

Synthetic ``FORCE_FINALIZE`` and ``ADAPTIVE_PARSE_FAILED_FINALIZE`` nodes are
not Planner training targets.  A parse-exhausted branch is marked for
trajectory-level DPO filtering; its failed Planner attempts are not charged to
any valid Planner action.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import math
import os
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Optional, Sequence

import yaml

import dhcg.params
import infer as inference


TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def token_stats(*items: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """Sum only token counters so direct action costs remain easy to audit."""
    return {
        key: sum(int((item or {}).get(key, 0) or 0) for item in items)
        for key in TOKEN_KEYS
    }


def zero_tokens() -> Dict[str, int]:
    return {key: 0 for key in TOKEN_KEYS}


def copy_tokens(item: Optional[Dict[str, Any]]) -> Dict[str, int]:
    return token_stats(item)


def compact_truncation_meta(meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Keep only non-text truncation state in an on-disk Worker record."""
    meta = meta or {}
    return {
        "finish_reason": str(meta.get("finish_reason", "") or ""),
        "completion_tokens": int(meta.get("completion_tokens", 0) or 0),
        "max_tokens": int(meta.get("max_tokens", 0) or 0),
        "completion_ratio": float(meta.get("completion_ratio", 0.0) or 0.0),
        "possibly_truncated": bool(meta.get("possibly_truncated", False)),
    }


def subtract_tokens(
    total: Optional[Dict[str, Any]],
    retained: Optional[Dict[str, Any]],
) -> Dict[str, int]:
    """Return a non-negative token difference for every standard counter."""
    return {
        key: max(0, int((total or {}).get(key, 0) or 0) - int((retained or {}).get(key, 0) or 0))
        for key in TOKEN_KEYS
    }


def worker_token_breakdown(layer_outputs: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """Split a Worker layer into actual, final-attempt, and retry-waste cost.

    ``infer.execute_layer`` exposes aggregate usage in its compatibility
    fields and the last attempt separately.  The last attempt is the primary
    training cost, whether it succeeds or remains truncated; aggregate and
    retry-waste values are audit-only metadata.
    """
    actual = token_stats(*layer_outputs)
    final_attempt = {
        key: sum(
            int(
                item.get(
                    f"final_attempt_{key}",
                    item.get(key, 0),
                )
                or 0
            )
            for item in layer_outputs
        )
        for key in TOKEN_KEYS
    }
    return {
        "actual": actual,
        "final_attempt": final_attempt,
        "retry_waste": subtract_tokens(actual, final_attempt),
    }


def planner_final_attempt_tokens(item: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """Return only the final valid Planner call's token cost.

    ``infer.py`` retains aggregate retry counters for backward compatibility,
    but a Planner DPO target exists only for the final successfully parsed
    output. Earlier invalid attempts therefore do not belong in its reward.
    """
    item = item or {}
    return {
        key: int(item.get(f"final_attempt_{key}", item.get(key, 0)) or 0)
        for key in TOKEN_KEYS
    }


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def dump_jsonl(rows: Iterable[Dict[str, Any]], path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def dump_json(data: Dict[str, Any], path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_checkpoint_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load a checkpoint artifact, tolerating one interrupted final line.

    ``save`` writes the JSON summary last.  During ``--resume`` the summary is
    therefore the commit marker; an abrupt stop can at most leave an
    incomplete *last* JSONL line from a later, uncommitted write.  Earlier
    malformed lines are treated as corruption instead of being silently
    ignored.
    """
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        lines = [(number, line) for number, line in enumerate(handle, start=1) if line.strip()]

    rows: List[Dict[str, Any]] = []
    for offset, (line_number, line) in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if offset == len(lines) - 1:
                print(
                    f"[Resume] Ignoring incomplete final JSONL line in {path}:{line_number}: {exc}",
                    flush=True,
                )
                continue
            raise ValueError(f"Corrupt checkpoint JSONL at {path}:{line_number}: {exc}") from exc
    return rows


def load_resume_state(
    paths: Dict[str, str],
    datasets: Sequence[str],
) -> tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    set[tuple[str, int]],
]:
    """Return the last committed checkpoint, filtered by its summary.

    The summary is written after every JSONL artifact.  Filtering artifacts by
    its problem/tree list prevents records from an interrupted, newer write
    from being mixed with the last committed checkpoint.
    """
    if not os.path.isfile(paths["summary"]):
        raise FileNotFoundError(
            "--resume requires an existing completed checkpoint summary: "
            f"{paths['summary']}"
        )
    with open(paths["summary"], "r", encoding="utf-8") as handle:
        summary = json.load(handle)

    previous_datasets = summary.get("datasets")
    if previous_datasets != list(datasets):
        raise ValueError(
            "The checkpoint datasets do not match this command: "
            f"checkpoint={previous_datasets!r}, requested={list(datasets)!r}"
        )
    problems = summary.get("problems")
    if not isinstance(problems, list):
        raise ValueError(f"Checkpoint summary has no valid problems list: {paths['summary']}")

    completed_keys: set[tuple[str, int]] = set()
    committed_tree_ids: set[str] = set()
    for item in problems:
        try:
            key = (str(item["dataset"]), int(item["problem_index"]))
            tree_id = str(item["tree_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Malformed problem record in {paths['summary']}: {item!r}") from exc
        if key in completed_keys:
            raise ValueError(f"Duplicate completed problem in {paths['summary']}: {key!r}")
        completed_keys.add(key)
        committed_tree_ids.add(tree_id)

    def artifact(name: str) -> List[Dict[str, Any]]:
        return [
            row for row in load_checkpoint_jsonl(paths[name])
            if str(row.get("tree_id", "")) in committed_tree_ids
        ]

    return (
        artifact("nodes"),
        artifact("workers"),
        artifact("generators"),
        artifact("trajectories"),
        problems,
        completed_keys,
    )


def compact_node_for_storage(node: Dict[str, Any]) -> Dict[str, Any]:
    """Drop duplicated/raw Planner fields that are not used by DPO."""
    dropped = {"messages", "raw_planner_output", "role_count", "role_names"}
    return {key: value for key, value in node.items() if key not in dropped}


def compact_worker_for_storage(worker: Dict[str, Any]) -> Dict[str, Any]:
    """Persist Worker audit metadata without prompt, output, or tool text."""
    identity_keys = (
        "worker_call_id", "tree_id", "node_id", "parent_node_id", "root_node_id",
        "dataset", "problem_id", "problem_index", "stage", "layer_index", "role_name",
    )
    token_keys = (
        *TOKEN_KEYS,
        "final_attempt_prompt_tokens", "final_attempt_completion_tokens", "final_attempt_total_tokens",
        "actual_total_prompt_tokens", "actual_total_completion_tokens", "actual_total_tokens",
        "retry_waste_prompt_tokens", "retry_waste_completion_tokens", "retry_waste_total_tokens",
    )
    status_keys = (
        "worker_api_calls", "worker_initial_possibly_truncated",
        "worker_truncation_retry_count", "worker_truncation_retry_resolved",
        "worker_truncation_retry_still_truncated", "finish_reason", "possibly_truncated",
    )
    compact = {
        key: worker[key]
        for key in (*identity_keys, *token_keys, *status_keys)
        if key in worker
    }
    compact["worker_output_sha256"] = str(
        worker.get("worker_output_sha256") or content_sha256(worker.get("output", ""))
    )
    compact["truncation_meta"] = compact_truncation_meta(worker.get("truncation_meta"))
    compact["initial_truncation_meta"] = compact_truncation_meta(
        worker.get("initial_truncation_meta")
    )
    compact["has_truncated_prompt_record"] = bool(
        worker.get("has_truncated_prompt_record", worker.get("truncated_prompt_record", {}))
    )
    return compact


def compact_generator_for_storage(generator: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the raw Generator completion once, but never its large prompt."""
    dropped = {
        "generator_prompt", "gold_answer", "stage", "layer_index", "stop_reason",
        "final_source_role_names", "final_role_names",
    }
    return {key: value for key, value in generator.items() if key not in dropped}


def compact_trajectory_for_storage(
    trajectory: Dict[str, Any],
    generator_call_id_by_terminal_node: Dict[str, str],
) -> Dict[str, Any]:
    """Avoid a second copy of raw Generator output in every trajectory."""
    compact = {
        key: value
        for key, value in trajectory.items()
        if key not in {"raw_generator_output", "gold_answer"}
    }
    if not compact.get("generator_call_id"):
        node_path = compact.get("node_path", []) or []
        if node_path:
            generator_call_id = generator_call_id_by_terminal_node.get(str(node_path[-1]))
            if generator_call_id:
                compact["generator_call_id"] = generator_call_id
    return compact


def split_csv(value: str) -> List[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def stable_hash(text: str) -> str:
    return inference.stable_hash(text)


def content_sha256(text: Any) -> str:
    """Use a named content hash for persisted Worker-output identity."""
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def stats_mean(values: Sequence[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0


def aggregate(values: Sequence[float], mode: str) -> float:
    if not values:
        return 0.0
    if str(mode).lower() == "max":
        return float(max(values))
    return stats_mean(values)


def load_prompt_module(module_name: str) -> None:
    """Point inference prompt builders at the selected prompt module."""
    module = importlib.import_module(module_name)
    required = ("PLANNER_SYSTEM_PROMPT", "INIT_PROMPT_TEMPLATE", "EXPAND_PROMPT_TEMPLATE")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise ValueError(f"Prompt module {module_name!r} is missing: {missing}")
    for name in required:
        setattr(inference, name, str(getattr(module, name)))


def build_benchmark(dataset_name: str, file_path: str) -> Any:
    bench_dic = dhcg.params.bench_dic
    if dataset_name not in bench_dic:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Available: {list(bench_dic.keys())}")
    spec = bench_dic[dataset_name]
    module = importlib.import_module(f"dhcg.benchmarks.{spec['benchmark_name']}")
    benchmark_cls = getattr(module, spec["module_name"])
    return benchmark_cls(name=dataset_name, file_path=file_path, log_path="")


def default_data_path(dataset_name: str, task: str) -> str:
    if task not in {"optimize", "inference", "test"}:
        raise ValueError("--task must be optimize, inference, or test")
    split = "validate" if task == "optimize" else "test"
    benchmark_name = dhcg.params.bench_dic[dataset_name]["benchmark_name"]
    data_group = "train" if task == "optimize" else "eval"
    return f"data/{data_group}/{benchmark_name}_{split}.jsonl"


def make_node(
    *,
    tree_id: str,
    node_id: str,
    parent_node_id: Optional[str],
    root_node_id: Optional[str],
    stage: str,
    action: str,
    layer_index: int,
    state_signature: str,
    candidate_index: int,
    prompt: str,
    planner_output: str,
    raw_planner_output: str,
    planner_tokens: Optional[Dict[str, Any]] = None,
    valid_parse: bool = True,
    fallback: bool = False,
    source_valid: bool = True,
    is_trainable_action: bool = True,
    terminal_reason: str = "",
    role_cfgs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "tree_id": tree_id,
        "node_id": node_id,
        "parent_node_id": parent_node_id,
        "root_node_id": root_node_id or node_id,
        "node_type": "terminal" if action == "FORCE_FINALIZE" else "planner_action",
        "stage": stage,
        "action": action,
        "layer_index": int(layer_index),
        "state_signature": state_signature,
        "candidate_index": int(candidate_index),
        "prompt": prompt,
        "planner_output": planner_output,
        "valid_parse": bool(valid_parse),
        "fallback": bool(fallback),
        "source_valid": bool(source_valid),
        "is_trainable_action": bool(is_trainable_action),
        "is_terminal": False,
        "terminal_reason": terminal_reason,
        "planner_tokens": copy_tokens(planner_tokens),
        "worker_tokens": zero_tokens(),
        "worker_actual_total_tokens": zero_tokens(),
        "worker_final_attempt_tokens": zero_tokens(),
        "worker_retry_waste_tokens": zero_tokens(),
        "generator_tokens": zero_tokens(),
        "step_tokens": copy_tokens(planner_tokens),
        "step_tokens_actual_total_worker": copy_tokens(planner_tokens),
        "step_tokens_worker_retry_waste": zero_tokens(),
        "worker_call_ids": [],
        "generator_call_id": None,
    }


def refresh_step_tokens(node: Dict[str, Any]) -> None:
    node["step_tokens"] = token_stats(
        node.get("planner_tokens"), node.get("worker_tokens"), node.get("generator_tokens")
    )
    node["step_tokens_actual_total_worker"] = token_stats(
        node.get("planner_tokens"),
        node.get("worker_actual_total_tokens"),
        node.get("generator_tokens"),
    )
    node["step_tokens_worker_retry_waste"] = copy_tokens(
        node.get("worker_retry_waste_tokens")
    )


def trajectory_step(node: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "node_id": node["node_id"],
        "parent_node_id": node.get("parent_node_id"),
        "stage": node.get("stage", ""),
        "action": node.get("action", ""),
        "layer_index": int(node.get("layer_index", 0) or 0),
        "candidate_index": int(node.get("candidate_index", 0) or 0),
        "state_signature": node.get("state_signature", ""),
        "is_trainable_action": bool(node.get("is_trainable_action", False)),
        "terminal_reason": node.get("terminal_reason", ""),
        "planner_tokens": copy_tokens(node.get("planner_tokens")),
        "worker_tokens": copy_tokens(node.get("worker_tokens")),
        "worker_actual_total_tokens": copy_tokens(node.get("worker_actual_total_tokens")),
        "worker_final_attempt_tokens": copy_tokens(node.get("worker_final_attempt_tokens")),
        "worker_retry_waste_tokens": copy_tokens(node.get("worker_retry_waste_tokens")),
        "generator_tokens": copy_tokens(node.get("generator_tokens")),
        "step_tokens": copy_tokens(node.get("step_tokens")),
        "step_tokens_actual_total_worker": copy_tokens(
            node.get("step_tokens_actual_total_worker")
        ),
        "step_tokens_worker_retry_waste": copy_tokens(
            node.get("step_tokens_worker_retry_waste")
        ),
        "worker_call_count": len(node.get("worker_call_ids", []) or []),
    }


def finish_trajectory(
    *,
    tree_id: str,
    root_node_id: str,
    generator_call_id: str,
    nodes_on_path: List[Dict[str, Any]],
    task_score: float,
    is_correct: int,
    extracted_prediction: str,
    pred_answer: Any,
    stop_reason: str,
) -> Dict[str, Any]:
    steps = [trajectory_step(node) for node in nodes_on_path]
    total_tokens = 0
    total_actual_total_worker_tokens = 0
    total_worker_retry_waste_tokens = 0
    for step in steps:
        total_tokens += int(step["step_tokens"]["total_tokens"])
        total_actual_total_worker_tokens += int(
            step["step_tokens_actual_total_worker"]["total_tokens"]
        )
        total_worker_retry_waste_tokens += int(
            step["step_tokens_worker_retry_waste"]["total_tokens"]
        )
        step["cumulative_total_tokens"] = total_tokens
        step["cumulative_actual_total_worker_tokens"] = total_actual_total_worker_tokens
        step["cumulative_worker_retry_waste_tokens"] = total_worker_retry_waste_tokens

    node_path = [step["node_id"] for step in steps]
    trajectory_id = stable_hash(tree_id + "\n" + "->".join(node_path))
    return {
        "trajectory_id": trajectory_id,
        "tree_id": tree_id,
        "root_node_id": root_node_id,
        "generator_call_id": generator_call_id,
        "node_path": node_path,
        "num_steps": len(steps),
        "num_trainable_actions": sum(1 for step in steps if step["is_trainable_action"]),
        "steps": steps,
        "task_score": float(task_score),
        "is_correct": int(is_correct),
        "pred_answer": str(pred_answer),
        "extracted_prediction": str(extracted_prediction),
        "stop_reason": stop_reason,
        "path_total_tokens": total_tokens,
        "path_actual_total_worker_tokens": total_actual_total_worker_tokens,
        "path_worker_retry_waste_tokens": total_worker_retry_waste_tokens,
        "token_accounting_consistent": total_tokens == sum(
            int(step["step_tokens"]["total_tokens"]) for step in steps
        ),
        "actual_total_worker_token_accounting_consistent": (
            total_actual_total_worker_tokens
            == sum(int(step["step_tokens_actual_total_worker"]["total_tokens"]) for step in steps)
        ),
        "worker_retry_waste_token_accounting_consistent": (
            total_worker_retry_waste_tokens
            == sum(int(step["step_tokens_worker_retry_waste"]["total_tokens"]) for step in steps)
        ),
    }


def attach_descendant_counts(
    nodes: List[Dict[str, Any]], trajectories: List[Dict[str, Any]]
) -> None:
    counts_by_node: Dict[str, int] = {}
    for trajectory in trajectories:
        for step in trajectory.get("steps", []):
            node_id = str(step["node_id"])
            counts_by_node[node_id] = counts_by_node.get(node_id, 0) + 1

    for node in nodes:
        node["num_descendant_trajectories"] = counts_by_node.get(
            str(node["node_id"]), 0
        )


class ProblemTreeCollector:
    def __init__(
        self,
        *,
        dataset_name: str,
        problem_index: int,
        problem: Dict[str, Any],
        benchmark: Any,
        planner_cfg: Dict[str, Any],
        worker_cfg: Dict[str, Any],
        generator_cfg: Dict[str, Any],
        graph_num: int,
        expand_num: int,
        max_depth: int,
        retry_rounds: int,
        max_width: int,
        quiet: bool,
        skip_problem_on_invalid_init: bool,
    ) -> None:
        pid_raw = inference.get_problem_id(problem, benchmark, problem_index)
        self.dataset_name = dataset_name
        self.problem_index = int(problem_index)
        self.problem_id = f"{dataset_name}:{pid_raw}"
        self.problem = problem
        self.benchmark = benchmark
        self.task_text = inference.get_task_text(problem, benchmark)
        self.gold_answer = inference.get_gold_answer(problem, benchmark)
        self.planner_cfg = planner_cfg
        self.worker_cfg = worker_cfg
        self.generator_cfg = generator_cfg
        self.graph_num = max(1, int(graph_num))
        self.expand_num = max(1, int(expand_num))
        self.max_depth = max(1, int(max_depth))
        self.retry_rounds = max(0, int(retry_rounds))
        self.max_width = max(1, int(max_width))
        self.quiet = bool(quiet)
        self.skip_problem_on_invalid_init = bool(skip_problem_on_invalid_init)
        self.tree_id = stable_hash(
            f"{self.dataset_name}\n{self.problem_id}\n{self.problem_index}"
        )
        self.nodes: List[Dict[str, Any]] = []
        self.worker_calls: List[Dict[str, Any]] = []
        self.generator_calls: List[Dict[str, Any]] = []
        self.trajectories: List[Dict[str, Any]] = []
        self.retry_exhaustions: List[Dict[str, Any]] = []
        self.init_invalid_diagnostics: List[Dict[str, Any]] = []

    def add_node(self, node: Dict[str, Any]) -> Dict[str, Any]:
        node.setdefault("dataset", self.dataset_name)
        node.setdefault("problem_id", self.problem_id)
        node.setdefault("problem_index", self.problem_index)
        self.nodes.append(node)
        return node

    def node_id(self, component: str) -> str:
        return stable_hash(f"{self.tree_id}\n{component}")

    @staticmethod
    def set_worker_token_breakdown(
        node: Dict[str, Any], layer_outputs: Sequence[Dict[str, Any]]
    ) -> None:
        """Store last-attempt tokens as primary cost and keep earlier cost for audit."""
        breakdown = worker_token_breakdown(layer_outputs)
        node["worker_tokens"] = copy_tokens(breakdown["final_attempt"])
        node["worker_final_attempt_tokens"] = copy_tokens(breakdown["final_attempt"])
        node["worker_actual_total_tokens"] = copy_tokens(breakdown["actual"])
        node["worker_retry_waste_tokens"] = copy_tokens(breakdown["retry_waste"])

    def add_worker_calls(
        self,
        *,
        node: Dict[str, Any],
        role_cfgs: List[Dict[str, Any]],
        layer_outputs: List[Dict[str, Any]],
    ) -> None:
        for index, output in enumerate(layer_outputs):
            role_name = str(output.get("role_name", "") or "")
            worker_id = stable_hash(f"{node['node_id']}\nworker\n{index}\n{role_name}")
            node["worker_call_ids"].append(worker_id)
            worker_output = str(output.get("output", "") or "")
            actual_tokens = copy_tokens(output)
            final_attempt_tokens = {
                key: int(output.get(f"final_attempt_{key}", actual_tokens[key]) or 0)
                for key in TOKEN_KEYS
            }
            retry_waste_tokens = subtract_tokens(actual_tokens, final_attempt_tokens)
            worker_record = {
                "worker_call_id": worker_id,
                "tree_id": self.tree_id,
                "node_id": node["node_id"],
                "parent_node_id": node.get("parent_node_id"),
                "root_node_id": node.get("root_node_id"),
                "dataset": self.dataset_name,
                "problem_id": self.problem_id,
                "problem_index": self.problem_index,
                "stage": node.get("stage", ""),
                "layer_index": node.get("layer_index", 0),
                "role_name": role_name,
                # The full Worker text is used online by the next Planner, but
                # is not useful for DPO and is deliberately never persisted.
                "worker_output_sha256": content_sha256(worker_output),
                # Primary token columns describe only the last Worker attempt:
                # a successful repair or the final failed repair attempt.
                **final_attempt_tokens,
                "final_attempt_prompt_tokens": final_attempt_tokens["prompt_tokens"],
                "final_attempt_completion_tokens": final_attempt_tokens["completion_tokens"],
                "final_attempt_total_tokens": final_attempt_tokens["total_tokens"],
                # Aggregate/retry fields support optional all-attempt token
                # accounting; the public default uses the final attempt.
                "actual_total_prompt_tokens": actual_tokens["prompt_tokens"],
                "actual_total_completion_tokens": actual_tokens["completion_tokens"],
                "actual_total_tokens": actual_tokens["total_tokens"],
                "retry_waste_prompt_tokens": retry_waste_tokens["prompt_tokens"],
                "retry_waste_completion_tokens": retry_waste_tokens["completion_tokens"],
                "retry_waste_total_tokens": retry_waste_tokens["total_tokens"],
                "worker_api_calls": int(output.get("worker_api_calls", 1) or 1),
                "worker_initial_possibly_truncated": bool(
                    output.get("worker_initial_possibly_truncated", False)
                ),
                "worker_truncation_retry_count": int(
                    output.get("worker_truncation_retry_count", 0) or 0
                ),
                "worker_truncation_retry_resolved": bool(
                    output.get("worker_truncation_retry_resolved", False)
                ),
                "worker_truncation_retry_still_truncated": bool(
                    output.get("worker_truncation_retry_still_truncated", False)
                ),
                "finish_reason": str(output.get("finish_reason", "") or ""),
                "possibly_truncated": bool(output.get("possibly_truncated", False)),
                "truncation_meta": compact_truncation_meta(output.get("truncation_meta")),
                "initial_truncation_meta": compact_truncation_meta(
                    output.get("initial_truncation_meta")
                ),
                "has_truncated_prompt_record": bool(output.get("truncated_prompt_record", {})),
            }
            self.worker_calls.append(worker_record)

    def finalize(
        self,
        *,
        node: Dict[str, Any],
        path_nodes: List[Dict[str, Any]],
        current_layer_outputs: List[Dict[str, Any]],
        final_source_role_names: Optional[List[str]],
        stop_reason: str,
    ) -> None:
        final_outputs = inference.select_final_layer_outputs(
            current_layer_outputs=current_layer_outputs,
            final_source_role_names=final_source_role_names or [],
        )
        pred_answer, raw_output, generator_tokens, _generator_prompt = inference.generator_answer(
            task_text=self.task_text,
            final_layer_outputs=final_outputs,
            generator_cfg=self.generator_cfg,
            benchmark=self.benchmark,
            gold_answer=self.gold_answer,
        )
        task_score, is_correct, extracted_prediction = inference.evaluate_prediction(
            pred_answer=pred_answer,
            gold_answer=self.gold_answer,
            benchmark=self.benchmark,
        )
        node["generator_tokens"] = copy_tokens(generator_tokens)
        node["is_terminal"] = True
        node["terminal_reason"] = stop_reason
        node["final_source_role_names"] = list(final_source_role_names or [])
        refresh_step_tokens(node)

        generator_id = stable_hash(f"{node['node_id']}\ngenerator")
        node["generator_call_id"] = generator_id
        self.generator_calls.append({
            "generator_call_id": generator_id,
            "tree_id": self.tree_id,
            "node_id": node["node_id"],
            "root_node_id": node.get("root_node_id"),
            "dataset": self.dataset_name,
            "problem_id": self.problem_id,
            "problem_index": self.problem_index,
            # Keep the raw final answer once, here.  The matching trajectory
            # stores generator_call_id rather than duplicating this text.
            "raw_generator_output": raw_output,
            "pred_answer": str(pred_answer),
            "extracted_prediction": str(extracted_prediction),
            "task_score": float(task_score),
            "is_correct": int(is_correct),
            **copy_tokens(generator_tokens),
        })
        self.trajectories.append(finish_trajectory(
            tree_id=self.tree_id,
            root_node_id=str(node.get("root_node_id") or node["node_id"]),
            generator_call_id=generator_id,
            nodes_on_path=path_nodes + [node],
            task_score=float(task_score),
            is_correct=int(is_correct),
            extracted_prediction=str(extracted_prediction),
            pred_answer=pred_answer,
            stop_reason=stop_reason,
        ))

    def forced_finalize(
        self,
        *,
        parent_node: Dict[str, Any],
        path_nodes: List[Dict[str, Any]],
        current_layer_outputs: List[Dict[str, Any]],
        layer_index: int,
        reason: str,
        planner_tokens: Optional[Dict[str, Any]] = None,
        state_signature: str = "",
        prompt: str = "",
    ) -> None:
        component = f"{parent_node['node_id']}/terminal/{reason}"
        node = self.add_node(make_node(
            tree_id=self.tree_id,
            node_id=self.node_id(component),
            parent_node_id=parent_node["node_id"],
            root_node_id=parent_node["root_node_id"],
            stage=reason,
            action="FORCE_FINALIZE",
            layer_index=layer_index,
            state_signature=state_signature,
            candidate_index=-1,
            prompt=prompt,
            planner_output="",
            raw_planner_output="",
            planner_tokens=planner_tokens,
            valid_parse=False,
            fallback=False,
            source_valid=False,
            is_trainable_action=False,
            terminal_reason=reason,
        ))
        self.finalize(
            node=node,
            path_nodes=path_nodes,
            current_layer_outputs=current_layer_outputs,
            final_source_role_names=[],
            stop_reason=reason,
        )

    def expand_from_state(
        self,
        *,
        current_layer_outputs: List[Dict[str, Any]],
        layer_index: int,
        parent_node: Dict[str, Any],
        path_nodes: List[Dict[str, Any]],
        path_component: str,
    ) -> None:
        if layer_index >= self.max_depth:
            self.forced_finalize(
                parent_node=parent_node,
                path_nodes=path_nodes,
                current_layer_outputs=current_layer_outputs,
                layer_index=layer_index,
                reason="FORCE_FINALIZE_MAX_DEPTH",
            )
            return

        prompt = inference.build_expand_prompt(
            task_text=self.task_text,
            previous_layer_outputs=current_layer_outputs,
            layer_index=layer_index + 1,
            max_width=self.max_width,
        )
        state_signature = stable_hash(prompt)
        source_names = [str(item.get("role_name", "") or "") for item in current_layer_outputs]
        candidates = inference.sample_adaptive_planner_candidates_with_retry(
            prompt=prompt,
            planner_cfg=self.planner_cfg,
            allowed_source_names=source_names,
            n=self.expand_num,
            retry_rounds=self.retry_rounds,
            max_width=self.max_width,
            retry_exhaustions=self.retry_exhaustions,
        )
        if not candidates:
            self.forced_finalize(
                parent_node=parent_node,
                path_nodes=path_nodes,
                current_layer_outputs=current_layer_outputs,
                layer_index=layer_index + 1,
                reason="ADAPTIVE_PARSE_FAILED_FINALIZE",
                # This invalid branch is discarded before preference construction.
                # Its failed Planner calls are not attached to a valid action.
                planner_tokens=zero_tokens(),
                state_signature=state_signature,
                prompt=prompt,
            )
            return

        for candidate in candidates:
            candidate_index = int(candidate.get("candidate_index", 0) or 0)
            parsed = candidate.get("parsed") or {}
            action = str(parsed.get("action", "EXPAND") or "EXPAND").upper()
            roles = list(parsed.get("agent_roles", []) or [])
            component = f"{path_component}/l{layer_index + 1}/c{candidate_index}"
            node = self.add_node(make_node(
                tree_id=self.tree_id,
                node_id=self.node_id(component),
                parent_node_id=parent_node["node_id"],
                root_node_id=parent_node["root_node_id"],
                stage="ADAPTIVE_EXPAND",
                action=action,
                layer_index=layer_index + 1,
                state_signature=state_signature,
                candidate_index=candidate_index,
                prompt=prompt,
                planner_output=inference.adaptive_planner_dict_to_text(parsed),
                raw_planner_output=str(candidate.get("text", "") or ""),
                planner_tokens=planner_final_attempt_tokens(candidate),
                valid_parse=True,
                fallback=False,
                source_valid=True,
                is_trainable_action=True,
                role_cfgs=roles,
            ))

            if action == "FINALIZE":
                self.finalize(
                    node=node,
                    path_nodes=path_nodes,
                    current_layer_outputs=current_layer_outputs,
                    final_source_role_names=list(parsed.get("final_source_role_names", []) or []),
                    stop_reason="ADAPTIVE_FINALIZE",
                )
                continue

            if action != "EXPAND" or not roles:
                node["is_trainable_action"] = False
                node["valid_parse"] = False
                node["terminal_reason"] = "EXPAND_NO_ROLES"
                self.forced_finalize(
                    parent_node=node,
                    path_nodes=path_nodes + [node],
                    current_layer_outputs=current_layer_outputs,
                    layer_index=layer_index + 1,
                    reason="EXPAND_NO_ROLES_FINALIZE",
                    state_signature=state_signature,
                    prompt=prompt,
                )
                continue

            inbox = inference.build_next_inbox(
                role_cfgs=roles,
                previous_layer_outputs=current_layer_outputs,
            )
            next_outputs, worker_tokens = inference.execute_layer(
                task_text=self.task_text,
                role_cfgs=roles,
                inbox_map=inbox,
                worker_cfg=self.worker_cfg,
                benchmark=self.benchmark,
                gold_answer=self.gold_answer,
            )
            self.set_worker_token_breakdown(node, next_outputs)
            refresh_step_tokens(node)
            self.add_worker_calls(node=node, role_cfgs=roles, layer_outputs=next_outputs)
            if not self.quiet:
                inference.print_planner_roles("ADAPTIVE_EXPAND", layer_index + 1, parsed)
                inference.print_layer_outputs(layer_index + 1, next_outputs)
            self.expand_from_state(
                current_layer_outputs=next_outputs,
                layer_index=layer_index + 1,
                parent_node=node,
                path_nodes=path_nodes + [node],
                path_component=component,
            )

    def run(self) -> Dict[str, Any]:
        init_candidates = inference.generate_init_candidates_for_problem(
            problem=self.problem,
            benchmark=self.benchmark,
            planner_cfg=self.planner_cfg,
            graph_num=self.graph_num,
            retry_rounds=self.retry_rounds,
            max_width=self.max_width,
            invalid_diagnostics=self.init_invalid_diagnostics,
        )
        invalid_initial = [
            candidate
            for candidate in init_candidates
            if bool((candidate.get("token_meta", {}) or {}).get("fallback", False))
            or not bool((candidate.get("token_meta", {}) or {}).get("valid_parse", False))
        ]
        if self.skip_problem_on_invalid_init and invalid_initial:
            return self.result(skipped=True, skip_reason="invalid_init_after_retry")

        for root_index, candidate in enumerate(init_candidates):
            token_meta = candidate.get("token_meta", {}) or {}
            parsed = candidate.get("parsed") or {}
            roles = list(parsed.get("agent_roles", []) or [])
            init_prompt = str(token_meta.get("init_prompt", "") or "")
            if not init_prompt:
                init_prompt = inference.build_init_prompt(self.task_text, max_width=self.max_width)
            component = f"root/{root_index}"
            root_node = self.add_node(make_node(
                tree_id=self.tree_id,
                node_id=self.node_id(component),
                parent_node_id=None,
                root_node_id=None,
                stage="INIT",
                action="INIT",
                layer_index=1,
                state_signature=stable_hash(init_prompt),
                candidate_index=root_index,
                prompt=init_prompt,
                planner_output=str(candidate.get("text", "") or ""),
                raw_planner_output=str(token_meta.get("raw_text", candidate.get("text", "")) or ""),
                planner_tokens=planner_final_attempt_tokens(token_meta),
                valid_parse=bool(token_meta.get("valid_parse", True)),
                fallback=bool(token_meta.get("fallback", False)),
                source_valid=True,
                is_trainable_action=(
                    bool(token_meta.get("valid_parse", True))
                    and not bool(token_meta.get("fallback", False))
                ),
                role_cfgs=roles,
            ))
            if not roles:
                root_node["is_trainable_action"] = False
                self.forced_finalize(
                    parent_node=root_node,
                    path_nodes=[root_node],
                    current_layer_outputs=[],
                    layer_index=1,
                    reason="INIT_NO_ROLES_FINALIZE",
                    state_signature=root_node["state_signature"],
                    prompt=init_prompt,
                )
                continue

            inbox = {str(role["role_name"]): "" for role in roles}
            first_outputs, worker_tokens = inference.execute_layer(
                task_text=self.task_text,
                role_cfgs=roles,
                inbox_map=inbox,
                worker_cfg=self.worker_cfg,
                benchmark=self.benchmark,
                gold_answer=self.gold_answer,
            )
            self.set_worker_token_breakdown(root_node, first_outputs)
            refresh_step_tokens(root_node)
            self.add_worker_calls(node=root_node, role_cfgs=roles, layer_outputs=first_outputs)
            if not self.quiet:
                inference.print_planner_roles("INIT", 1, parsed)
                inference.print_layer_outputs(1, first_outputs)
            self.expand_from_state(
                current_layer_outputs=first_outputs,
                layer_index=1,
                parent_node=root_node,
                path_nodes=[root_node],
                path_component=component,
            )

        attach_descendant_counts(self.nodes, self.trajectories)
        return self.result(skipped=False, skip_reason="")

    def result(self, *, skipped: bool, skip_reason: str) -> Dict[str, Any]:
        return {
            "tree_id": self.tree_id,
            "dataset": self.dataset_name,
            "problem_id": self.problem_id,
            "problem_index": self.problem_index,
            "question": self.task_text,
            "gold_answer": self.gold_answer,
            "skipped": bool(skipped),
            "skip_reason": skip_reason,
            "nodes": self.nodes,
            "worker_calls": self.worker_calls,
            "generator_calls": self.generator_calls,
            "trajectories": self.trajectories,
            "retry_exhaustions": self.retry_exhaustions,
            "init_invalid_diagnostics": self.init_invalid_diagnostics,
        }


def run_one_problem(**kwargs: Any) -> Dict[str, Any]:
    return ProblemTreeCollector(**kwargs).run()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate branch-complete step-wise rollout data using infer.py's "
            "Planner/Worker/Generator execution path."
        )
    )
    parser.add_argument("--datasets", required=True, help="Comma-separated benchmark names.")
    parser.add_argument("--data_files", default="", help="Optional JSONL paths aligned with --datasets.")
    parser.add_argument("--task", default="optimize", choices=["optimize", "inference", "test"])
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument(
        "--base_url",
        default="",
        help="Override Planner, Worker, and Generator base_url together for one vLLM replica.",
    )
    parser.add_argument("--planner_base_url", default="", help="Override planner.base_url only.")
    parser.add_argument("--worker_base_url", default="", help="Override worker.base_url only.")
    parser.add_argument("--generator_base_url", default="", help="Override generator.base_url only.")
    parser.add_argument(
        "--planner_temperature",
        type=float,
        default=0.7,
        help="Planner sampling temperature used during trajectory collection.",
    )
    parser.add_argument("--output_dir", default="outputs/rollouts")
    parser.add_argument("--epoch", default="0")
    parser.add_argument("--prompt_module", default="dhcg.planner_prompts")
    parser.add_argument("--max_problems_per_dataset", type=int, default=None)
    parser.add_argument("--graph_num", type=int, default=3, help="INIT candidates sampled per problem.")
    parser.add_argument("--expand_num", type=int, default=3, help="Planner candidates sampled per adaptive state.")
    parser.add_argument("--max_depth", type=int, default=None, help="Override rollout.max_depth.")
    parser.add_argument("--max_width", type=int, default=None, help="Override planner.max_width.")
    parser.add_argument("--worker_concurrency", type=int, default=None)
    parser.add_argument("--problem_concurrency", type=int, default=1)
    parser.add_argument(
        "--save_every",
        type=int,
        default=100,
        help="Checkpoint after this many completed problems; checkpoints rewrite accumulated JSONL files.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Continue from the last complete summary checkpoint in --output_dir. "
            "Already committed (dataset, problem_index) pairs are skipped."
        ),
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--skip_problem_on_invalid_init", action="store_true")
    parser.add_argument(
        "--stop_after_first_dataset",
        action="store_true",
        help=(
            "Process only the first dataset in --datasets.  This keeps the full dataset "
            "list for --resume compatibility while reserving later datasets for separate workers."
        ),
    )
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not math.isfinite(float(args.planner_temperature)) or float(args.planner_temperature) < 0:
        raise ValueError("--planner_temperature must be finite and non-negative.")
    if int(args.graph_num) < 1 or int(args.expand_num) < 1:
        raise ValueError("--graph_num and --expand_num must be at least 1.")


def main() -> None:
    args = parse_args()
    validate_args(args)
    load_prompt_module(args.prompt_module)

    datasets = split_csv(args.datasets)
    data_files = split_csv(args.data_files)
    if not datasets:
        raise ValueError("--datasets cannot be empty")
    if data_files and len(data_files) != len(datasets):
        raise ValueError("--data_files must have the same number of entries as --datasets")

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if "CUDA_VISIBLE_DEVICES" in config:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(config["CUDA_VISIBLE_DEVICES"])

    planner_cfg = dict(config.get("planner", {}))
    worker_cfg = dict(config.get("worker", config.get("executor", {})))
    generator_cfg = dict(config.get("generator", worker_cfg))
    rollout_cfg = dict(config.get("rollout", {}))
    planner_cfg["temperature"] = float(args.planner_temperature)
    if args.base_url:
        planner_cfg["base_url"] = args.base_url
        worker_cfg["base_url"] = args.base_url
        generator_cfg["base_url"] = args.base_url
    if args.planner_base_url:
        planner_cfg["base_url"] = args.planner_base_url
    if args.worker_base_url:
        worker_cfg["base_url"] = args.worker_base_url
    if args.generator_base_url:
        generator_cfg["base_url"] = args.generator_base_url
    for name, cfg in (("planner", planner_cfg), ("worker", worker_cfg), ("generator", generator_cfg)):
        for key in ("base_url", "model"):
            if key not in cfg:
                raise ValueError(f"Missing {name}.{key} in {args.config}")

    inference.apply_reproducibility_overrides(
        planner_cfg=planner_cfg,
        worker_cfg=worker_cfg,
        generator_cfg=generator_cfg,
        deterministic=bool(args.deterministic),
        seed=args.seed,
    )
    if args.worker_concurrency is not None:
        worker_cfg["concurrency"] = int(args.worker_concurrency)

    base_python_tool_cfg = inference.merge_python_tool_config(
        (config.get("tools", {}) or {}).get("python", {}), worker_cfg
    )
    base_code_feedback_cfg = dict(
        ((config.get("tools", {}) or {}).get("code_feedback", {}) or {})
    )
    max_depth = int(args.max_depth or rollout_cfg.get("max_depth", 4))
    max_width = int(args.max_width or planner_cfg.get("max_width", 5))
    retry_rounds = int(planner_cfg.get("retry_rounds", 5))
    ensure_dir(args.output_dir)
    paths = {
        "nodes": os.path.join(args.output_dir, f"stepwise_tree_nodes-{args.epoch}.jsonl"),
        "workers": os.path.join(args.output_dir, f"stepwise_worker_calls-{args.epoch}.jsonl"),
        "generators": os.path.join(args.output_dir, f"stepwise_generator_calls-{args.epoch}.jsonl"),
        "trajectories": os.path.join(args.output_dir, f"stepwise_trajectories-{args.epoch}.jsonl"),
        "summary": os.path.join(args.output_dir, f"stepwise_summary-{args.epoch}.json"),
    }
    all_nodes: List[Dict[str, Any]] = []
    all_workers: List[Dict[str, Any]] = []
    all_generators: List[Dict[str, Any]] = []
    all_trajectories: List[Dict[str, Any]] = []
    problems: List[Dict[str, Any]] = []
    completed_problem_keys: set[tuple[str, int]] = set()
    initial_completed_problems = 0
    if args.resume:
        (
            all_nodes,
            all_workers,
            all_generators,
            all_trajectories,
            problems,
            completed_problem_keys,
        ) = load_resume_state(paths, datasets)
        initial_completed_problems = len(problems)
        print(
            "[Resume] Loaded last committed checkpoint: "
            f"problems={initial_completed_problems} nodes={len(all_nodes)} "
            f"workers={len(all_workers)} generators={len(all_generators)} "
            f"trajectories={len(all_trajectories)}",
            flush=True,
        )

    datasets_to_process = datasets[:1] if args.stop_after_first_dataset else datasets
    if args.stop_after_first_dataset:
        print(
            f"[Dataset scope] Processing first dataset only: {datasets_to_process[0]}. "
            "Later datasets are intentionally left pending.",
            flush=True,
        )

    def save() -> None:
        generator_call_id_by_terminal_node = {
            str(record.get("node_id", "")): str(record.get("generator_call_id", ""))
            for record in all_generators
            if record.get("node_id") and record.get("generator_call_id")
        }
        # Apply the compact schema at every checkpoint, including after
        # --resume from an older, verbose checkpoint.
        dump_jsonl((compact_node_for_storage(item) for item in all_nodes), paths["nodes"])
        dump_jsonl((compact_worker_for_storage(item) for item in all_workers), paths["workers"])
        dump_jsonl(
            (compact_generator_for_storage(item) for item in all_generators),
            paths["generators"],
        )
        dump_jsonl(
            (
                compact_trajectory_for_storage(item, generator_call_id_by_terminal_node)
                for item in all_trajectories
            ),
            paths["trajectories"],
        )
        summary = {
            "mode": "branch_complete_stepwise_rollout_v3_compact_last_worker_attempt",
            "execution_backend": "infer.py execution primitives",
            "datasets": datasets,
            "num_problems": len(problems),
            "num_skipped_problems": sum(1 for item in problems if item["skipped"]),
            "num_tree_nodes": len(all_nodes),
            "num_trainable_action_nodes": sum(
                1 for node in all_nodes if bool(node.get("is_trainable_action", False))
            ),
            "num_worker_calls": len(all_workers),
            "num_generator_calls": len(all_generators),
            "num_trajectories": len(all_trajectories),
            "correct_trajectories": sum(int(item.get("is_correct", 0) or 0) for item in all_trajectories),
            "trajectory_accuracy": (
                sum(int(item.get("is_correct", 0) or 0) for item in all_trajectories)
                / max(1, len(all_trajectories))
            ),
            "average_path_total_tokens": stats_mean([
                float(item.get("path_total_tokens", 0) or 0) for item in all_trajectories
            ]),
            "trajectory_recording": {
                "terminal_fields": ["task_score", "is_correct"],
                "direct_cost_field": "step_tokens",
                "worker_token_accounting": "last_attempt",
                "last_attempt_definition": (
                    "last Worker API attempt: successful repair when resolved, "
                    "otherwise the final failed repair attempt"
                ),
                "audit_fields": [
                    "worker_actual_total_tokens",
                    "worker_retry_waste_tokens",
                ],
            },
            "sampling": {
                "graph_num": int(args.graph_num),
                "expand_num": int(args.expand_num),
                "max_depth": max_depth,
                "max_width": max_width,
                "retry_rounds": retry_rounds,
                "problem_concurrency": int(args.problem_concurrency),
                "worker_concurrency": int(worker_cfg.get("concurrency", worker_cfg.get("max_workers", 1))),
            },
            "resume": {
                "enabled": bool(args.resume),
                "initial_completed_problems": initial_completed_problems,
            },
            "server_base_urls": {
                "planner": planner_cfg.get("base_url", ""),
                "worker": worker_cfg.get("base_url", ""),
                "generator": generator_cfg.get("base_url", ""),
            },
            "worker_tool_policy": {
                "python_tool_prompt_injection": False,
                "python_tool_execution": False,
                "policy": (
                    "For rollout consistency, the Worker Python tool is disabled "
                    "for every dataset. Code feedback remains independently enabled for configured "
                    "code datasets."
                ),
                "code_feedback_requested": bool(base_code_feedback_cfg.get("enabled", False)),
            },
            "paths": paths,
            "problems": problems,
        }
        dump_json(summary, paths["summary"])

    def collect_result(result: Dict[str, Any]) -> None:
        key = (str(result["dataset"]), int(result["problem_index"]))
        if key in completed_problem_keys:
            raise RuntimeError(f"Attempted to collect an already committed problem: {key!r}")
        all_nodes.extend(result["nodes"])
        all_workers.extend(result["worker_calls"])
        all_generators.extend(result["generator_calls"])
        all_trajectories.extend(result["trajectories"])
        problems.append({
            "tree_id": result["tree_id"],
            "dataset": result["dataset"],
            "problem_id": result["problem_id"],
            "problem_index": result["problem_index"],
            "skipped": bool(result["skipped"]),
            "skip_reason": result["skip_reason"],
            "num_nodes": len(result["nodes"]),
            "num_trajectories": len(result["trajectories"]),
            "num_retry_exhaustions": len(result["retry_exhaustions"]),
            "num_init_invalid_diagnostics": len(result["init_invalid_diagnostics"]),
        })
        completed_problem_keys.add(key)

    completed_since_save = 0
    for dataset_index, dataset_name in enumerate(datasets_to_process):
        data_file = data_files[dataset_index] if data_files else default_data_path(dataset_name, args.task)
        dataset = load_jsonl(data_file)
        if args.max_problems_per_dataset and args.max_problems_per_dataset > 0:
            dataset = dataset[: int(args.max_problems_per_dataset)]
        pending_items = [
            (index, problem)
            for index, problem in enumerate(dataset)
            if (dataset_name, index) not in completed_problem_keys
        ]
        benchmark = build_benchmark(dataset_name, data_file)
        worker_cfg_for_dataset = copy.deepcopy(worker_cfg)
        worker_cfg_for_dataset["python_tool"] = inference.make_python_tool_config(
            base_python_tool_cfg, dataset_name=dataset_name
        )
        # Keep training rollouts consistent: no Worker-side Python
        # protocol injection and no execution for any dataset.  This is
        # intentionally independent of code_feedback below, which still tests
        # generated KodCode candidates after the Worker call.
        worker_cfg_for_dataset["python_tool"]["enabled"] = False
        worker_cfg_for_dataset["python_tool"]["prompt_injection_enabled"] = False
        worker_cfg_for_dataset["python_tool"]["execution_enabled"] = False
        worker_cfg_for_dataset["code_feedback"] = inference.make_code_feedback_config(
            base_code_feedback_cfg, dataset_name=dataset_name
        )
        print(
            f"[Dataset] {dataset_name}: total={len(dataset)} "
            f"completed={len(dataset) - len(pending_items)} pending={len(pending_items)} "
            f"from {data_file}",
            flush=True,
        )

        common = {
            "dataset_name": dataset_name,
            "benchmark": benchmark,
            "planner_cfg": planner_cfg,
            "worker_cfg": worker_cfg_for_dataset,
            "generator_cfg": generator_cfg,
            "graph_num": args.graph_num,
            "expand_num": args.expand_num,
            "max_depth": max_depth,
            "retry_rounds": retry_rounds,
            "max_width": max_width,
            "quiet": args.quiet,
            "skip_problem_on_invalid_init": args.skip_problem_on_invalid_init,
        }

        if int(args.problem_concurrency) <= 1:
            result_iter = (
                run_one_problem(problem_index=index, problem=problem, **common)
                for index, problem in pending_items
            )
            for result in result_iter:
                collect_result(result)
                completed_since_save += 1
                if completed_since_save >= max(1, int(args.save_every)):
                    save()
                    completed_since_save = 0
        else:
            with ThreadPoolExecutor(max_workers=max(1, int(args.problem_concurrency))) as executor:
                futures = {
                    executor.submit(run_one_problem, problem_index=index, problem=problem, **common): index
                    for index, problem in pending_items
                }
                for future in as_completed(futures):
                    result = future.result()
                    collect_result(result)
                    completed_since_save += 1
                    if completed_since_save >= max(1, int(args.save_every)):
                        save()
                        completed_since_save = 0

    save()
    print(
        "[Done] "
        f"nodes={len(all_nodes)} workers={len(all_workers)} "
        f"generators={len(all_generators)} trajectories={len(all_trajectories)}\n"
        f"[Saved] {paths['summary']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
