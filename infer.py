#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import re
import json
import yaml
import hashlib
import argparse
import importlib
import statistics
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
try:
    from termcolor import cprint
except Exception:
    def cprint(text: Any, color: Optional[str] = None, **kwargs: Any) -> None:
        print(text, **kwargs)

import dhcg.params
from dhcg.benchmarks.generator_prompts import (
    build_answer_generator_prompt,
    build_moa_aggregation_system_prompt,
)
from dhcg.planner_prompts import EXPAND_PROMPT_TEMPLATE, INIT_PROMPT_TEMPLATE, PLANNER_SYSTEM_PROMPT
from dhcg.python_tool import (
    make_python_tool_config,
    merge_python_tool_config,
    prepare_worker_python_tool_prompt,
    postprocess_layer_tool_outputs,
)
from dhcg.code_feedback import (
    make_code_feedback_config,
    postprocess_worker_code_feedback,
)

# ============================================================
# IO / Utils
# ============================================================

def ensure_directory_exists(directory: str) -> None:
    if directory and not os.path.exists(directory):
        os.makedirs(directory)


def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def dump_jsonl(items: List[Dict[str, Any]], file_path: str) -> None:
    ensure_directory_exists(os.path.dirname(file_path))
    with open(file_path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def append_jsonl(item: Dict[str, Any], file_path: str) -> None:
    ensure_directory_exists(os.path.dirname(file_path))
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def stable_hash(text: str) -> str:
    return hashlib.sha1(str(text).encode("utf-8")).hexdigest()


def split_csv(text: str) -> List[str]:
    return [x.strip() for x in str(text or "").split(",") if x.strip()]


ABLATION_MODE_ALIASES = {
    "none": "none",
    "full_connectivity": "full_connectivity",
    "full_connection": "full_connectivity",
    "full_connect": "full_connectivity",
    "routing": "full_connectivity",
    "fixed_depth_3": "fixed_depth_3",
    "fixed_depth": "fixed_depth_3",
    "depth": "fixed_depth_3",
    "fixed_width_3": "fixed_width_3",
    "fixed_role_count_3": "fixed_width_3",
    "fixed_roles": "fixed_width_3",
    "width": "fixed_width_3",
    "planner_free_static_3x3": "planner_free_static_3x3",
    "planner_free": "planner_free_static_3x3",
    "static_3x3": "planner_free_static_3x3",
    "static_workflow": "planner_free_static_3x3",
    "shared_prompt": "shared_prompt",
    "shared_worker_prompt": "shared_prompt",
    "fixed_prompt": "shared_prompt",
}


def normalize_ablation_mode(value: Any) -> str:
    """Return the canonical name for a supported inference ablation."""
    key = str(value or "none").strip().lower().replace("-", "_")
    mode = ABLATION_MODE_ALIASES.get(key)
    if mode is None:
        supported = ", ".join(sorted({x for x in ABLATION_MODE_ALIASES.values() if x != "none"}))
        raise ValueError(f"Unsupported --ablation_mode={value!r}. Supported modes: none, {supported}.")
    return mode


def append_ablation_prompt_constraint(
    prompt: str,
    ablation_mode: str,
    stage: str,
    force_expand: bool = False,
) -> str:
    """Attach an explicit protocol constraint for planner-side ablations.

    Runtime validation below is still authoritative.  This instruction reduces
    avoidable retry calls by making the Planner aware of the experimental
    topology before it produces JSON.
    """
    mode = normalize_ablation_mode(ablation_mode)
    constraints: List[str] = []

    if mode == "fixed_width_3":
        if stage == "INIT":
            constraints.append(
                "This is the fixed-width-3 ablation: `agent_roles` MUST contain "
                "exactly 3 role objects."
            )
        else:
            constraints.append(
                "This is the fixed-width-3 ablation: if `action` is `EXPAND`, "
                "`agent_roles` MUST contain exactly 3 role objects."
            )

    if mode == "full_connectivity" and stage == "ADAPTIVE_EXPAND":
        constraints.append(
            "This is the full-connectivity ablation: Planner routing selections are ignored at "
            "execution time. Every next-layer role and the final generator will receive all "
            "available previous-layer outputs."
        )

    if force_expand:
        constraints.append(
            "This is the fixed-depth-3 ablation. You MUST set `action` to `EXPAND` "
            "and provide valid next-layer roles; do not use `FINALIZE` at this stage."
        )

    if not constraints:
        return prompt

    return (
        f"{prompt.rstrip()}\n\n"
        "### DHCG ABLATION CONSTRAINT (highest priority)\n- "
        + "\n- ".join(constraints)
        + "\n"
    )


def build_fallback_roles(
    task_text: str,
    count: int,
    prefix: str = "FallbackGeneralReasoner",
) -> List[Dict[str, Any]]:
    """Make valid, distinct fallback roles while preserving a fixed width."""
    count = max(1, int(count))
    roles: List[Dict[str, Any]] = []
    for idx in range(count):
        role_index = idx + 1
        roles.append({
            "role_name": f"{prefix}{role_index}",
            "instruction_prompt": (
                f"Independently solve the task carefully. This is fallback expert {role_index} "
                f"of {count}; provide a rigorous candidate answer and check important assumptions. "
                f"Task: {task_text}"
            ),
        })
    return roles


SHARED_WORKER_PROMPT = (
    "Solve the original task and provide a candidate answer."
)


def build_static_3x3_roles(
    layer_index: int,
    previous_role_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Return three neutral workers with one shared prompt for the static baseline."""
    if layer_index < 1 or layer_index > 3:
        raise ValueError(f"Static 3x3 layer must be in [1, 3], got {layer_index}.")

    roles: List[Dict[str, Any]] = []
    for role_index in range(1, 4):
        role = {
            "role_name": f"StaticWorkerL{layer_index}R{role_index}",
            "instruction_prompt": SHARED_WORKER_PROMPT,
        }
        if previous_role_names is not None:
            role["source_role_names"] = list(previous_role_names)
        roles.append(role)
    return roles


def normalize_shared_prompt_roles(
    role_cfgs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Keep the Planner role object intact, except for the worker instruction.

    This is deliberately the only intervention in the shared-prompt ablation:
    Planner inputs/outputs, role names, role count, depth, and source-role
    routing are all left unchanged. Role names remain internal identifiers for
    routing and audit logs, but are not injected into the worker system prompt
    in this ablation. The resulting objects are used only by the worker
    executor; raw Planner output remains available in its record.
    """
    normalized: List[Dict[str, Any]] = []
    for role in role_cfgs:
        normalized_role = dict(role)
        normalized_role["instruction_prompt"] = SHARED_WORKER_PROMPT
        normalized.append(normalized_role)
    return normalized


def short_text(text: str, max_chars: int = 1200) -> str:
    text = str(text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[TRUNCATED]..."


def get_problem_id(problem: Dict[str, Any], benchmark: Any, fallback_idx: int) -> str:
    if hasattr(benchmark, "get_problem_id"):
        try:
            pid = benchmark.get_problem_id(problem)
            if pid is not None:
                return str(pid)
        except Exception:
            pass

    for key in ["id", "problem_id", "question", "task_id"]:
        if key in problem:
            return str(problem[key])

    return str(fallback_idx)


def get_task_text(problem: Dict[str, Any], benchmark: Any) -> str:
    if hasattr(benchmark, "get_task_text"):
        try:
            text = benchmark.get_task_text(problem)
            if isinstance(text, str) and text.strip():
                return text.strip()
        except Exception:
            pass

    if hasattr(benchmark, "get_graph_input_text"):
        try:
            text = benchmark.get_graph_input_text(problem)
            if isinstance(text, str) and text.strip():
                return text.strip()
        except Exception:
            pass

    for key in ["question", "task", "problem", "query", "prompt"]:
        if key in problem and str(problem[key]).strip():
            return str(problem[key]).strip()

    return json.dumps(problem, ensure_ascii=False)


def get_gold_answer(problem: Dict[str, Any], benchmark: Any) -> Any:
    if hasattr(benchmark, "get_gold_answer"):
        try:
            return benchmark.get_gold_answer(problem)
        except Exception:
            pass

    for key in ["gold_answer", "answer", "target", "label"]:
        if key in problem:
            return problem[key]

    return ""


def merge_token_stats(*stats_list: Dict[str, Any]) -> Dict[str, Any]:
    merged = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "planner_prompt_tokens": 0,
        "planner_completion_tokens": 0,
        "planner_total_tokens": 0,
        "worker_prompt_tokens": 0,
        "worker_completion_tokens": 0,
        "worker_total_tokens": 0,
        "generator_prompt_tokens": 0,
        "generator_completion_tokens": 0,
        "generator_total_tokens": 0,
        "worker_calls": 0,
        "worker_api_calls": 0,
        "worker_possibly_truncated": 0,
        "worker_initial_possibly_truncated": 0,
        "worker_finish_reason_length": 0,
        "worker_near_max_tokens": 0,
        "worker_truncation_retry_count": 0,
        "worker_truncation_retry_resolved": 0,
        "worker_truncation_retry_still_truncated": 0,
        "worker_max_completion_ratio": 0.0,
        "worker_truncated_prompt_records": [],
        "generator_api_calls": 0,
        "generator_initial_possibly_truncated": 0,
        "generator_truncation_retry_count": 0,
        "generator_truncation_retry_resolved": 0,
        "generator_truncation_retry_still_truncated": 0,
        "generator_max_completion_ratio": 0.0,
    }

    for stats in stats_list:
        if not stats:
            continue
        merged["prompt_tokens"] += int(stats.get("prompt_tokens", 0) or 0)
        merged["completion_tokens"] += int(stats.get("completion_tokens", 0) or 0)
        merged["total_tokens"] += int(stats.get("total_tokens", 0) or 0)
        for component in ("planner", "worker", "generator"):
            for token_kind in ("prompt", "completion", "total"):
                key = f"{component}_{token_kind}_tokens"
                merged[key] += int(stats.get(key, 0) or 0)
        merged["worker_calls"] += int(stats.get("worker_calls", 0) or 0)
        merged["worker_api_calls"] += int(stats.get("worker_api_calls", 0) or 0)
        merged["worker_possibly_truncated"] += int(stats.get("worker_possibly_truncated", 0) or 0)
        merged["worker_initial_possibly_truncated"] += int(
            stats.get("worker_initial_possibly_truncated", 0) or 0
        )
        merged["worker_finish_reason_length"] += int(stats.get("worker_finish_reason_length", 0) or 0)
        merged["worker_near_max_tokens"] += int(stats.get("worker_near_max_tokens", 0) or 0)
        merged["worker_truncation_retry_count"] += int(
            stats.get("worker_truncation_retry_count", 0) or 0
        )
        merged["worker_truncation_retry_resolved"] += int(
            stats.get("worker_truncation_retry_resolved", 0) or 0
        )
        merged["worker_truncation_retry_still_truncated"] += int(
            stats.get("worker_truncation_retry_still_truncated", 0) or 0
        )
        merged["worker_max_completion_ratio"] = max(
            float(merged.get("worker_max_completion_ratio", 0.0) or 0.0),
            float(stats.get("worker_max_completion_ratio", 0.0) or 0.0),
        )
        merged["worker_truncated_prompt_records"].extend(
            list(stats.get("worker_truncated_prompt_records", []) or [])
        )
        merged["generator_api_calls"] += int(stats.get("generator_api_calls", 0) or 0)
        merged["generator_initial_possibly_truncated"] += int(
            stats.get("generator_initial_possibly_truncated", 0) or 0
        )
        merged["generator_truncation_retry_count"] += int(
            stats.get("generator_truncation_retry_count", 0) or 0
        )
        merged["generator_truncation_retry_resolved"] += int(
            stats.get("generator_truncation_retry_resolved", 0) or 0
        )
        merged["generator_truncation_retry_still_truncated"] += int(
            stats.get("generator_truncation_retry_still_truncated", 0) or 0
        )
        merged["generator_max_completion_ratio"] = max(
            float(merged.get("generator_max_completion_ratio", 0.0) or 0.0),
            float(stats.get("generator_max_completion_ratio", 0.0) or 0.0),
        )

    return merged


def component_token_fields(stats: Dict[str, Any]) -> Dict[str, int]:
    """Return stable per-component token fields for predictions and summaries."""
    return {
        f"{component}_{token_kind}_tokens": int(
            stats.get(f"{component}_{token_kind}_tokens", 0) or 0
        )
        for component in ("planner", "worker", "generator")
        for token_kind in ("prompt", "completion", "total")
    }


def build_worker_truncation_meta(
    result: Dict[str, Any],
    max_tokens: int,
    near_limit_ratio: float = 0.95,
) -> Dict[str, Any]:
    max_tokens = max(1, int(max_tokens or 1))
    near_limit_ratio = min(1.0, max(0.5, float(near_limit_ratio or 0.95)))
    completion_tokens = int(result.get("completion_tokens", 0) or 0)
    finish_reason = str(result.get("finish_reason", "") or "").strip().lower()
    completion_ratio = completion_tokens / max_tokens
    finish_reason_length = finish_reason == "length"
    near_max_tokens = completion_tokens > 0 and completion_ratio >= near_limit_ratio

    return {
        "finish_reason": finish_reason,
        "max_tokens": max_tokens,
        "completion_tokens": completion_tokens,
        "completion_ratio": completion_ratio,
        "near_limit_ratio": near_limit_ratio,
        "finish_reason_length": bool(finish_reason_length),
        "near_max_tokens": bool(near_max_tokens),
        "possibly_truncated": bool(finish_reason_length or near_max_tokens),
    }


def collect_worker_truncation_stats(outputs: List[Dict[str, Any]]) -> Dict[str, Any]:
    metas = [
        x.get("truncation_meta", {}) or {}
        for x in outputs
        if isinstance(x, dict)
    ]

    prompt_records = [
        x.get("truncated_prompt_record", {}) or {}
        for x in outputs
        if isinstance(x, dict) and bool(x.get("truncated_prompt_record", {}))
    ]

    return {
        "worker_calls": len(metas),
        "worker_api_calls": sum(
            int(x.get("worker_api_calls", 1 + int(x.get("worker_truncation_retry_count", 0) or 0)) or 1)
            for x in outputs
            if isinstance(x, dict)
        ),
        "worker_possibly_truncated": sum(1 for x in metas if bool(x.get("possibly_truncated", False))),
        "worker_initial_possibly_truncated": sum(
            1
            for x in outputs
            if isinstance(x, dict) and bool(x.get("worker_initial_possibly_truncated", False))
        ),
        "worker_finish_reason_length": sum(1 for x in metas if bool(x.get("finish_reason_length", False))),
        "worker_near_max_tokens": sum(1 for x in metas if bool(x.get("near_max_tokens", False))),
        "worker_truncation_retry_count": sum(
            int(x.get("worker_truncation_retry_count", 0) or 0)
            for x in outputs
            if isinstance(x, dict)
        ),
        "worker_truncation_retry_resolved": sum(
            1
            for x in outputs
            if isinstance(x, dict) and bool(x.get("worker_truncation_retry_resolved", False))
        ),
        "worker_truncation_retry_still_truncated": sum(
            1
            for x in outputs
            if isinstance(x, dict) and bool(x.get("worker_truncation_retry_still_truncated", False))
        ),
        "worker_max_completion_ratio": max(
            [float(x.get("completion_ratio", 0.0) or 0.0) for x in metas] or [0.0]
        ),
        "worker_truncated_prompt_records": prompt_records,
    }


def worker_truncation_fields(stats: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "worker_calls": int(stats.get("worker_calls", 0) or 0),
        "worker_api_calls": int(stats.get("worker_api_calls", 0) or 0),
        "worker_possibly_truncated": int(stats.get("worker_possibly_truncated", 0) or 0),
        "worker_initial_possibly_truncated": int(
            stats.get("worker_initial_possibly_truncated", 0) or 0
        ),
        "worker_finish_reason_length": int(stats.get("worker_finish_reason_length", 0) or 0),
        "worker_near_max_tokens": int(stats.get("worker_near_max_tokens", 0) or 0),
        "worker_truncation_retry_count": int(stats.get("worker_truncation_retry_count", 0) or 0),
        "worker_truncation_retry_resolved": int(
            stats.get("worker_truncation_retry_resolved", 0) or 0
        ),
        "worker_truncation_retry_still_truncated": int(
            stats.get("worker_truncation_retry_still_truncated", 0) or 0
        ),
        "worker_max_completion_ratio": float(stats.get("worker_max_completion_ratio", 0.0) or 0.0),
        "worker_truncated_prompt_records": list(stats.get("worker_truncated_prompt_records", []) or []),
        "generator_api_calls": int(stats.get("generator_api_calls", 0) or 0),
        "generator_initial_possibly_truncated": int(
            stats.get("generator_initial_possibly_truncated", 0) or 0
        ),
        "generator_truncation_retry_count": int(
            stats.get("generator_truncation_retry_count", 0) or 0
        ),
        "generator_truncation_retry_resolved": int(
            stats.get("generator_truncation_retry_resolved", 0) or 0
        ),
        "generator_truncation_retry_still_truncated": int(
            stats.get("generator_truncation_retry_still_truncated", 0) or 0
        ),
        "generator_max_completion_ratio": float(
            stats.get("generator_max_completion_ratio", 0.0) or 0.0
        ),
    }


def summarize_worker_truncation_from_predictions(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_calls = sum(int(x.get("worker_calls", 0) or 0) for x in predictions)
    total_api_calls = sum(int(x.get("worker_api_calls", 0) or 0) for x in predictions)
    possibly_truncated = sum(int(x.get("worker_possibly_truncated", 0) or 0) for x in predictions)
    initially_truncated = sum(
        int(x.get("worker_initial_possibly_truncated", 0) or 0)
        for x in predictions
    )
    finish_reason_length = sum(int(x.get("worker_finish_reason_length", 0) or 0) for x in predictions)
    near_max_tokens = sum(int(x.get("worker_near_max_tokens", 0) or 0) for x in predictions)
    retry_count = sum(int(x.get("worker_truncation_retry_count", 0) or 0) for x in predictions)
    retry_resolved = sum(int(x.get("worker_truncation_retry_resolved", 0) or 0) for x in predictions)
    retry_still_truncated = sum(
        int(x.get("worker_truncation_retry_still_truncated", 0) or 0)
        for x in predictions
    )
    affected_problems = sum(1 for x in predictions if int(x.get("worker_possibly_truncated", 0) or 0) > 0)
    max_ratio = max([float(x.get("worker_max_completion_ratio", 0.0) or 0.0) for x in predictions] or [0.0])

    return {
        "total_worker_calls": total_calls,
        "total_worker_api_calls": total_api_calls,
        "initially_truncated_calls": initially_truncated,
        "possibly_truncated_calls": possibly_truncated,
        "finish_reason_length_calls": finish_reason_length,
        "near_max_token_calls": near_max_tokens,
        "truncation_retry_count": retry_count,
        "truncation_retry_resolved_calls": retry_resolved,
        "truncation_retry_still_truncated_calls": retry_still_truncated,
        "affected_problems": affected_problems,
        "possibly_truncated_call_rate": possibly_truncated / max(1, total_calls),
        "initially_truncated_call_rate": initially_truncated / max(1, total_calls),
        "truncation_retry_resolved_rate": retry_resolved / max(1, retry_count),
        "truncation_retry_still_truncated_rate": retry_still_truncated / max(1, retry_count),
        "affected_problem_rate": affected_problems / max(1, len(predictions)),
        "max_completion_ratio": max_ratio,
    }


def summarize_generator_truncation_from_predictions(
    predictions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    initial = sum(
        int(x.get("generator_initial_possibly_truncated", 0) or 0)
        for x in predictions
    )
    retry_count = sum(
        int(x.get("generator_truncation_retry_count", 0) or 0)
        for x in predictions
    )
    retry_resolved = sum(
        int(x.get("generator_truncation_retry_resolved", 0) or 0)
        for x in predictions
    )
    retry_still_truncated = sum(
        int(x.get("generator_truncation_retry_still_truncated", 0) or 0)
        for x in predictions
    )
    return {
        "total_generator_api_calls": sum(
            int(x.get("generator_api_calls", 0) or 0) for x in predictions
        ),
        "initially_truncated_calls": initial,
        "truncation_retry_count": retry_count,
        "truncation_retry_resolved_calls": retry_resolved,
        "truncation_retry_still_truncated_calls": retry_still_truncated,
        "affected_problems": sum(
            1 for x in predictions
            if int(x.get("generator_initial_possibly_truncated", 0) or 0) > 0
        ),
        "initially_truncated_rate": initial / max(1, len(predictions)),
        "truncation_retry_resolved_rate": retry_resolved / max(1, retry_count),
        "truncation_retry_still_truncated_rate": retry_still_truncated / max(1, retry_count),
        "max_completion_ratio": max(
            [float(x.get("generator_max_completion_ratio", 0.0) or 0.0) for x in predictions]
            or [0.0]
        ),
    }


def summarize_component_tokens_from_predictions(
    predictions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Summarize planner, worker, and generator usage independently."""
    result: Dict[str, Any] = {}
    for component in ("planner", "worker", "generator"):
        prompt_tokens = sum(
            int(pred.get(f"{component}_prompt_tokens", 0) or 0)
            for pred in predictions
        )
        completion_tokens = sum(
            int(pred.get(f"{component}_completion_tokens", 0) or 0)
            for pred in predictions
        )
        total_tokens = sum(
            int(pred.get(f"{component}_total_tokens", 0) or 0)
            for pred in predictions
        )
        result[component] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "avg_prompt_tokens_per_problem": prompt_tokens / max(1, len(predictions)),
            "avg_completion_tokens_per_problem": completion_tokens / max(1, len(predictions)),
            "avg_total_tokens_per_problem": total_tokens / max(1, len(predictions)),
        }
    return result


def summarize_adaptive_invalid_diagnostics(diagnostics: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_reason: Dict[str, int] = {}
    by_finish_reason: Dict[str, int] = {}
    by_json_source: Dict[str, int] = {}
    possibly_truncated = 0
    finish_reason_length = 0
    near_max_tokens = 0
    max_completion_ratio = 0.0

    for item in diagnostics or []:
        reason = str(item.get("reason", "") or "UNKNOWN").strip() or "UNKNOWN"
        by_reason[reason] = by_reason.get(reason, 0) + 1

        json_source = str(item.get("json_source", "") or "unknown").strip() or "unknown"
        by_json_source[json_source] = by_json_source.get(json_source, 0) + 1

        generation = item.get("generation", {}) or {}
        finish_reason = str(generation.get("finish_reason", "") or "unknown").strip() or "unknown"
        by_finish_reason[finish_reason] = by_finish_reason.get(finish_reason, 0) + 1

        if bool(generation.get("possibly_truncated", False)):
            possibly_truncated += 1
        if finish_reason == "length":
            finish_reason_length += 1

        completion_ratio = float(generation.get("completion_ratio", 0.0) or 0.0)
        max_completion_ratio = max(max_completion_ratio, completion_ratio)
        if completion_ratio >= 0.95:
            near_max_tokens += 1

    return {
        "total_invalid_attempts": len(diagnostics or []),
        "by_reason": by_reason,
        "by_finish_reason": by_finish_reason,
        "by_json_source": by_json_source,
        "possibly_truncated_attempts": possibly_truncated,
        "finish_reason_length_attempts": finish_reason_length,
        "near_max_token_attempts": near_max_tokens,
        "max_completion_ratio": max_completion_ratio,
    }


def summarize_init_invalid_diagnostics(diagnostics: List[Dict[str, Any]]) -> Dict[str, Any]:
    return summarize_adaptive_invalid_diagnostics(diagnostics)


def summarize_adaptive_invalid_from_predictions(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_invalid_attempts = 0
    by_reason: Dict[str, int] = {}
    by_finish_reason: Dict[str, int] = {}
    by_json_source: Dict[str, int] = {}
    possibly_truncated = 0
    finish_reason_length = 0
    near_max_tokens = 0
    affected_problems = 0
    max_completion_ratio = 0.0

    def add_counts(dst: Dict[str, int], src: Dict[str, Any]) -> None:
        for key, value in (src or {}).items():
            key = str(key)
            dst[key] = dst.get(key, 0) + int(value or 0)

    for pred in predictions or []:
        summary = pred.get("adaptive_invalid_summary", {}) or {}
        invalid_attempts = int(summary.get("total_invalid_attempts", 0) or 0)
        total_invalid_attempts += invalid_attempts
        if invalid_attempts > 0:
            affected_problems += 1

        add_counts(by_reason, summary.get("by_reason", {}) or {})
        add_counts(by_finish_reason, summary.get("by_finish_reason", {}) or {})
        add_counts(by_json_source, summary.get("by_json_source", {}) or {})

        possibly_truncated += int(summary.get("possibly_truncated_attempts", 0) or 0)
        finish_reason_length += int(summary.get("finish_reason_length_attempts", 0) or 0)
        near_max_tokens += int(summary.get("near_max_token_attempts", 0) or 0)
        max_completion_ratio = max(
            max_completion_ratio,
            float(summary.get("max_completion_ratio", 0.0) or 0.0),
        )

    return {
        "total_invalid_attempts": total_invalid_attempts,
        "affected_problems": affected_problems,
        "affected_problem_rate": affected_problems / max(1, len(predictions or [])),
        "by_reason": by_reason,
        "by_finish_reason": by_finish_reason,
        "by_json_source": by_json_source,
        "possibly_truncated_attempts": possibly_truncated,
        "finish_reason_length_attempts": finish_reason_length,
        "near_max_token_attempts": near_max_tokens,
        "possibly_truncated_attempt_rate": possibly_truncated / max(1, total_invalid_attempts),
        "max_completion_ratio": max_completion_ratio,
    }


def summarize_init_invalid_from_predictions(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_invalid_attempts = 0
    by_reason: Dict[str, int] = {}
    by_finish_reason: Dict[str, int] = {}
    by_json_source: Dict[str, int] = {}
    possibly_truncated = 0
    finish_reason_length = 0
    near_max_tokens = 0
    affected_problems = 0
    fallback_problems = 0
    max_completion_ratio = 0.0

    def add_counts(dst: Dict[str, int], src: Dict[str, Any]) -> None:
        for key, value in (src or {}).items():
            key = str(key)
            dst[key] = dst.get(key, 0) + int(value or 0)

    for pred in predictions or []:
        summary = pred.get("init_invalid_summary", {}) or {}
        invalid_attempts = int(summary.get("total_invalid_attempts", 0) or 0)
        total_invalid_attempts += invalid_attempts
        if invalid_attempts > 0:
            affected_problems += 1
        if int(summary.get("fallback_count", 0) or 0) > 0:
            fallback_problems += 1

        add_counts(by_reason, summary.get("by_reason", {}) or {})
        add_counts(by_finish_reason, summary.get("by_finish_reason", {}) or {})
        add_counts(by_json_source, summary.get("by_json_source", {}) or {})

        possibly_truncated += int(summary.get("possibly_truncated_attempts", 0) or 0)
        finish_reason_length += int(summary.get("finish_reason_length_attempts", 0) or 0)
        near_max_tokens += int(summary.get("near_max_token_attempts", 0) or 0)
        max_completion_ratio = max(
            max_completion_ratio,
            float(summary.get("max_completion_ratio", 0.0) or 0.0),
        )

    return {
        "total_invalid_attempts": total_invalid_attempts,
        "affected_problems": affected_problems,
        "affected_problem_rate": affected_problems / max(1, len(predictions or [])),
        "fallback_problems": fallback_problems,
        "fallback_problem_rate": fallback_problems / max(1, len(predictions or [])),
        "by_reason": by_reason,
        "by_finish_reason": by_finish_reason,
        "by_json_source": by_json_source,
        "possibly_truncated_attempts": possibly_truncated,
        "finish_reason_length_attempts": finish_reason_length,
        "near_max_token_attempts": near_max_tokens,
        "possibly_truncated_attempt_rate": possibly_truncated / max(1, total_invalid_attempts),
        "max_completion_ratio": max_completion_ratio,
    }


def summarize_planner_invalid_from_predictions(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    init_summary = summarize_init_invalid_from_predictions(predictions)
    adaptive_summary = summarize_adaptive_invalid_from_predictions(predictions)

    def merge_counts(*items: Dict[str, Any]) -> Dict[str, int]:
        merged: Dict[str, int] = {}
        for item in items:
            for key, value in (item or {}).items():
                key = str(key)
                merged[key] = merged.get(key, 0) + int(value or 0)
        return merged

    total_invalid_attempts = (
        int(init_summary.get("total_invalid_attempts", 0) or 0)
        + int(adaptive_summary.get("total_invalid_attempts", 0) or 0)
    )

    affected_problems = 0
    for pred in predictions or []:
        init_invalid = int(
            (pred.get("init_invalid_summary", {}) or {}).get("total_invalid_attempts", 0)
            or 0
        )
        adaptive_invalid = int(
            (pred.get("adaptive_invalid_summary", {}) or {}).get("total_invalid_attempts", 0)
            or 0
        )
        if init_invalid + adaptive_invalid > 0:
            affected_problems += 1

    possibly_truncated = (
        int(init_summary.get("possibly_truncated_attempts", 0) or 0)
        + int(adaptive_summary.get("possibly_truncated_attempts", 0) or 0)
    )
    finish_reason_length = (
        int(init_summary.get("finish_reason_length_attempts", 0) or 0)
        + int(adaptive_summary.get("finish_reason_length_attempts", 0) or 0)
    )
    near_max_tokens = (
        int(init_summary.get("near_max_token_attempts", 0) or 0)
        + int(adaptive_summary.get("near_max_token_attempts", 0) or 0)
    )

    return {
        "total_invalid_attempts": total_invalid_attempts,
        "affected_problems": affected_problems,
        "affected_problem_rate": affected_problems / max(1, len(predictions or [])),
        "by_stage": {
            "init": {
                "total_invalid_attempts": int(init_summary.get("total_invalid_attempts", 0) or 0),
                "affected_problems": int(init_summary.get("affected_problems", 0) or 0),
                "fallback_problems": int(init_summary.get("fallback_problems", 0) or 0),
            },
            "adaptive": {
                "total_invalid_attempts": int(adaptive_summary.get("total_invalid_attempts", 0) or 0),
                "affected_problems": int(adaptive_summary.get("affected_problems", 0) or 0),
            },
        },
        "by_reason": merge_counts(
            init_summary.get("by_reason", {}) or {},
            adaptive_summary.get("by_reason", {}) or {},
        ),
        "by_finish_reason": merge_counts(
            init_summary.get("by_finish_reason", {}) or {},
            adaptive_summary.get("by_finish_reason", {}) or {},
        ),
        "by_json_source": merge_counts(
            init_summary.get("by_json_source", {}) or {},
            adaptive_summary.get("by_json_source", {}) or {},
        ),
        "possibly_truncated_attempts": possibly_truncated,
        "finish_reason_length_attempts": finish_reason_length,
        "near_max_token_attempts": near_max_tokens,
        "possibly_truncated_attempt_rate": possibly_truncated / max(1, total_invalid_attempts),
        "max_completion_ratio": max(
            float(init_summary.get("max_completion_ratio", 0.0) or 0.0),
            float(adaptive_summary.get("max_completion_ratio", 0.0) or 0.0),
        ),
    }


def summarize_planner_retry_exhaustion_from_predictions(
    predictions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    init_exhausted = sum(
        1 for pred in predictions
        if bool(pred.get("init_retry_exhausted", False))
    )
    adaptive_exhausted = sum(
        1 for pred in predictions
        if bool(pred.get("adaptive_retry_exhausted", False))
    )
    total_exhausted = sum(
        1 for pred in predictions
        if bool(pred.get("planner_retry_exhausted", False))
    )
    exhaustion_events = [
        event
        for pred in predictions
        for event in (pred.get("retry_exhaustion_events", []) or [])
    ]
    return {
        "total_exhausted_problems": total_exhausted,
        "init_exhausted_problems": init_exhausted,
        "adaptive_exhausted_problems": adaptive_exhausted,
        "exhausted_problem_rate": total_exhausted / max(1, len(predictions)),
        "exhaustion_events": len(exhaustion_events),
        "exhaustion_prompt_tokens": sum(
            int(event.get("prompt_tokens", 0) or 0) for event in exhaustion_events
        ),
        "exhaustion_completion_tokens": sum(
            int(event.get("completion_tokens", 0) or 0) for event in exhaustion_events
        ),
        "exhaustion_total_tokens": sum(
            int(event.get("total_tokens", 0) or 0) for event in exhaustion_events
        ),
    }


def _planner_record_role_count(record: Dict[str, Any]) -> Optional[int]:
    if "role_count" in record:
        try:
            return max(0, int(record.get("role_count", 0) or 0))
        except Exception:
            pass

    obj = load_json_object_from_text(record.get("planner_output", ""))
    if not isinstance(obj, dict):
        return None

    roles = obj.get("agent_roles", [])
    if isinstance(roles, list):
        return len(roles)

    return None


def _summarize_int_values(values: List[int]) -> Dict[str, Any]:
    dist: Dict[str, int] = {}
    for value in values:
        key = str(int(value))
        dist[key] = dist.get(key, 0) + 1

    total = len(values)
    return {
        "total_records": total,
        "by_role_count": dict(sorted(dist.items(), key=lambda x: int(x[0]))),
        "avg_role_count": (sum(values) / max(1, total)),
        "min_role_count": min(values) if values else None,
        "max_role_count": max(values) if values else None,
    }


def summarize_role_count_distribution_from_planner_records(
    planner_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    first_layer_counts: List[int] = []
    later_layer_counts: List[int] = []
    later_counts_by_layer: Dict[str, List[int]] = {}
    adaptive_action_counts: Dict[str, int] = {}
    missing_role_count_records = 0

    for record in planner_records or []:
        if not isinstance(record, dict):
            continue

        stage = str(record.get("stage", "") or "").strip().upper()
        action = str(record.get("action", "") or "").strip().upper()
        role_count = _planner_record_role_count(record)

        if role_count is None:
            missing_role_count_records += 1
            continue

        if stage == "INIT":
            first_layer_counts.append(role_count)
            continue

        if stage == "ADAPTIVE_EXPAND":
            action_key = action or "UNKNOWN"
            adaptive_action_counts[action_key] = adaptive_action_counts.get(action_key, 0) + 1

            # FINALIZE records intentionally have zero generated roles; the
            # distribution below describes only actual next-layer role creation.
            if action != "EXPAND":
                continue

            later_layer_counts.append(role_count)
            layer_index = int(record.get("layer_index", 0) or 0)
            layer_key = str(layer_index) if layer_index > 0 else "unknown"
            later_counts_by_layer.setdefault(layer_key, []).append(role_count)

    by_layer_summary = {
        key: _summarize_int_values(values)
        for key, values in sorted(
            later_counts_by_layer.items(),
            key=lambda x: int(x[0]) if str(x[0]).isdigit() else 10**9,
        )
    }

    return {
        "first_layer": _summarize_int_values(first_layer_counts),
        "second_and_later_layers": {
            **_summarize_int_values(later_layer_counts),
            "by_layer": by_layer_summary,
            "adaptive_action_counts": dict(sorted(adaptive_action_counts.items())),
        },
        "missing_role_count_records": missing_role_count_records,
        "policy": (
            "first_layer counts roles from INIT records; "
            "second_and_later_layers counts roles only from ADAPTIVE_EXPAND records whose action is EXPAND. "
            "FINALIZE records are tracked in adaptive_action_counts but are not included in role-count distribution."
        ),
    }


def summarize_first_layer_role_count_accuracy(
    predictions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    buckets: Dict[int, Dict[str, Any]] = {}
    missing_role_count = 0

    for pred in predictions or []:
        if not isinstance(pred, dict):
            continue

        raw_count = pred.get("best_init_role_count", pred.get("init_role_count", None))
        try:
            role_count = int(raw_count)
        except Exception:
            missing_role_count += 1
            continue

        if role_count < 0:
            missing_role_count += 1
            continue

        bucket = buckets.setdefault(
            role_count,
            {
                "num_problems": 0,
                "num_correct": 0,
                "total_score": 0.0,
                "total_tokens": 0,
            },
        )
        bucket["num_problems"] += 1
        bucket["num_correct"] += int(pred.get("is_correct", 0) or 0)
        bucket["total_score"] += float(pred.get("score", 0.0) or 0.0)
        bucket["total_tokens"] += int(pred.get("best_total_tokens", 0) or 0)

    by_role_count: Dict[str, Dict[str, Any]] = {}
    for role_count, bucket in sorted(buckets.items(), key=lambda x: x[0]):
        num_problems = int(bucket["num_problems"])
        num_correct = int(bucket["num_correct"])
        total_score = float(bucket["total_score"])
        total_tokens = int(bucket["total_tokens"])
        by_role_count[str(role_count)] = {
            "num_problems": num_problems,
            "num_correct": num_correct,
            "accuracy": num_correct / max(1, num_problems),
            "avg_score": total_score / max(1, num_problems),
            "avg_total_tokens": total_tokens / max(1, num_problems),
        }

    return {
        "total_records": sum(int(x["num_problems"]) for x in by_role_count.values()),
        "by_role_count": by_role_count,
        "missing_role_count_predictions": missing_role_count,
        "policy": (
            "Groups final predictions by the role_count of the selected INIT plan "
            "and reports final-answer accuracy within each first-layer role-count bucket."
        ),
    }


def parse_difficulty_value(value: Any, fallback_level: Any = None) -> Optional[float]:
    for raw in [value, fallback_level]:
        if raw is None:
            continue

        text = str(raw).strip()
        if not text:
            continue

        try:
            return float(text)
        except Exception:
            pass

        match = re.search(r"-?\d+(?:\.\d+)?", text)
        if match:
            try:
                return float(match.group(0))
            except Exception:
                pass

    return None


def format_difficulty_bucket(value: Optional[float], level: Any = None) -> str:
    if value is not None:
        if float(value).is_integer():
            return f"Level {int(value)}"
        return f"Difficulty {value:g}"

    level_text = str(level or "").strip()
    return level_text if level_text else "UNKNOWN"


def _pearson_correlation(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None

    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    denom_x = sum((x - mean_x) ** 2 for x in xs)
    denom_y = sum((y - mean_y) ** 2 for y in ys)
    if denom_x <= 0 or denom_y <= 0:
        return None

    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / ((denom_x * denom_y) ** 0.5)


def _rank_values(values: List[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * len(values)
    i = 0

    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j

    return ranks


def _spearman_correlation(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return _pearson_correlation(_rank_values(xs), _rank_values(ys))


def summarize_difficulty_adaptation(
    predictions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    buckets: Dict[str, Dict[str, Any]] = {}
    missing_difficulty = 0
    numeric_pairs: List[Tuple[float, Dict[str, Any]]] = []

    for pred in predictions or []:
        if not isinstance(pred, dict):
            continue

        difficulty_value = parse_difficulty_value(
            pred.get("difficulty", None),
            pred.get("level", None),
        )
        level_key = format_difficulty_bucket(difficulty_value, pred.get("level", None))

        if difficulty_value is None:
            missing_difficulty += 1
        else:
            numeric_pairs.append((difficulty_value, pred))

        bucket = buckets.setdefault(
            level_key,
            {
                "num_problems": 0,
                "num_correct": 0,
                "total_score": 0.0,
                "total_worker_calls": 0,
                "total_leaf_depth": 0,
                "total_init_role_count": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_tokens": 0,
                "depth_distribution": {},
                "init_role_count_distribution": {},
                "stop_reason_counts": {},
            },
        )

        worker_calls = int(pred.get("worker_calls", 0) or 0)
        leaf_depth = int(pred.get("best_leaf_depth", pred.get("leaf_depth", 0)) or 0)
        init_role_count = int(pred.get("best_init_role_count", pred.get("init_role_count", 0)) or 0)
        prompt_tokens = int(pred.get("best_prompt_tokens", 0) or 0)
        completion_tokens = int(pred.get("best_completion_tokens", 0) or 0)
        total_tokens = int(pred.get("best_total_tokens", 0) or 0)
        stop_reason = str(pred.get("stop_reason", "") or "UNKNOWN").strip() or "UNKNOWN"

        bucket["num_problems"] += 1
        bucket["num_correct"] += int(pred.get("is_correct", 0) or 0)
        bucket["total_score"] += float(pred.get("score", 0.0) or 0.0)
        bucket["total_worker_calls"] += worker_calls
        bucket["total_leaf_depth"] += leaf_depth
        bucket["total_init_role_count"] += init_role_count
        bucket["total_prompt_tokens"] += prompt_tokens
        bucket["total_completion_tokens"] += completion_tokens
        bucket["total_tokens"] += total_tokens

        depth_key = str(leaf_depth)
        role_key = str(init_role_count)
        bucket["depth_distribution"][depth_key] = bucket["depth_distribution"].get(depth_key, 0) + 1
        bucket["init_role_count_distribution"][role_key] = (
            bucket["init_role_count_distribution"].get(role_key, 0) + 1
        )
        bucket["stop_reason_counts"][stop_reason] = bucket["stop_reason_counts"].get(stop_reason, 0) + 1

    by_difficulty: Dict[str, Dict[str, Any]] = {}
    for level_key, bucket in sorted(
        buckets.items(),
        key=lambda x: (
            parse_difficulty_value(x[0]) is None,
            parse_difficulty_value(x[0]) or 10**9,
            x[0],
        ),
    ):
        num_problems = int(bucket["num_problems"])
        num_correct = int(bucket["num_correct"])
        total_score = float(bucket["total_score"])
        total_worker_calls = int(bucket["total_worker_calls"])
        total_leaf_depth = int(bucket["total_leaf_depth"])
        total_init_role_count = int(bucket["total_init_role_count"])
        total_tokens = int(bucket["total_tokens"])
        stop_reason_counts = dict(sorted(bucket["stop_reason_counts"].items()))
        finalize_count = sum(
            count
            for reason, count in stop_reason_counts.items()
            if "FINALIZE" in reason and "FORCE" not in reason
        )
        force_max_depth_count = int(stop_reason_counts.get("FORCE_FINALIZE_MAX_DEPTH", 0))
        avg_worker_calls = total_worker_calls / max(1, num_problems)
        avg_leaf_depth = total_leaf_depth / max(1, num_problems)
        avg_init_role_count = total_init_role_count / max(1, num_problems)
        avg_total_tokens = total_tokens / max(1, num_problems)

        by_difficulty[level_key] = {
            "num_problems": num_problems,
            "num_correct": num_correct,
            "accuracy": num_correct / max(1, num_problems),
            "avg_score": total_score / max(1, num_problems),
            "avg_num_agents": avg_worker_calls,
            "avg_graph_depth": avg_leaf_depth,
            "avg_tokens": avg_total_tokens,
            "avg_worker_calls": avg_worker_calls,
            "avg_leaf_depth": avg_leaf_depth,
            "avg_init_role_count": avg_init_role_count,
            "avg_prompt_tokens": int(bucket["total_prompt_tokens"]) / max(1, num_problems),
            "avg_completion_tokens": int(bucket["total_completion_tokens"]) / max(1, num_problems),
            "avg_total_tokens": avg_total_tokens,
            "score_per_worker_call": total_score / max(1, total_worker_calls),
            "worker_calls_per_correct": total_worker_calls / max(1, num_correct),
            "finalize_rate": finalize_count / max(1, num_problems),
            "force_max_depth_rate": force_max_depth_count / max(1, num_problems),
            "depth_distribution": dict(
                sorted(bucket["depth_distribution"].items(), key=lambda x: int(x[0]) if x[0].isdigit() else 10**9)
            ),
            "init_role_count_distribution": dict(
                sorted(bucket["init_role_count_distribution"].items(), key=lambda x: int(x[0]) if x[0].isdigit() else 10**9)
            ),
            "stop_reason_counts": stop_reason_counts,
        }

    xs = [float(x) for x, _ in numeric_pairs]

    def collect_metric(field: str) -> List[float]:
        out: List[float] = []
        for _, pred in numeric_pairs:
            try:
                out.append(float(pred.get(field, 0.0) or 0.0))
            except Exception:
                out.append(0.0)
        return out

    worker_calls = collect_metric("worker_calls")
    leaf_depths = [
        float(pred.get("best_leaf_depth", pred.get("leaf_depth", 0)) or 0)
        for _, pred in numeric_pairs
    ]
    init_role_counts = [
        float(pred.get("best_init_role_count", pred.get("init_role_count", 0)) or 0)
        for _, pred in numeric_pairs
    ]
    total_tokens = collect_metric("best_total_tokens")
    scores = collect_metric("score")

    numeric_keys = [
        key for key in by_difficulty.keys()
        if parse_difficulty_value(key) is not None
    ]
    hard_easy_delta: Dict[str, Any] = {}
    if len(numeric_keys) >= 2:
        easy_key = numeric_keys[0]
        hard_key = numeric_keys[-1]
        easy = by_difficulty[easy_key]
        hard = by_difficulty[hard_key]

        def delta(metric: str) -> float:
            return float(hard.get(metric, 0.0) or 0.0) - float(easy.get(metric, 0.0) or 0.0)

        hard_easy_delta = {
            "easy_bucket": easy_key,
            "hard_bucket": hard_key,
            "avg_num_agents_delta": delta("avg_num_agents"),
            "avg_graph_depth_delta": delta("avg_graph_depth"),
            "avg_tokens_delta": delta("avg_tokens"),
            "avg_worker_calls_delta": delta("avg_worker_calls"),
            "avg_leaf_depth_delta": delta("avg_leaf_depth"),
            "avg_init_role_count_delta": delta("avg_init_role_count"),
            "avg_total_tokens_delta": delta("avg_total_tokens"),
            "accuracy_delta": delta("accuracy"),
        }

    return {
        "total_records": sum(int(x["num_problems"]) for x in by_difficulty.values()),
        "missing_difficulty": missing_difficulty,
        "by_difficulty": by_difficulty,
        "correlations": {
            "pearson_difficulty_vs_worker_calls": _pearson_correlation(xs, worker_calls),
            "spearman_difficulty_vs_worker_calls": _spearman_correlation(xs, worker_calls),
            "pearson_difficulty_vs_leaf_depth": _pearson_correlation(xs, leaf_depths),
            "spearman_difficulty_vs_leaf_depth": _spearman_correlation(xs, leaf_depths),
            "pearson_difficulty_vs_init_role_count": _pearson_correlation(xs, init_role_counts),
            "spearman_difficulty_vs_init_role_count": _spearman_correlation(xs, init_role_counts),
            "pearson_difficulty_vs_total_tokens": _pearson_correlation(xs, total_tokens),
            "spearman_difficulty_vs_total_tokens": _spearman_correlation(xs, total_tokens),
            "pearson_difficulty_vs_score": _pearson_correlation(xs, scores),
            "spearman_difficulty_vs_score": _spearman_correlation(xs, scores),
        },
        "hard_easy_delta": hard_easy_delta,
        "policy": (
            "Groups predictions by numeric difficulty/level. worker_calls is the total number of selected-path "
            "Worker role executions and is also reported as avg_num_agents. avg_graph_depth/avg_leaf_depth is the "
            "selected finalization depth; avg_init_role_count is the number of first-layer agents in the selected "
            "root plan."
        ),
    }


# ============================================================
# Planner parsing
# ============================================================

def remove_think_blocks(text: str) -> str:
    text = str(text or "")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.I | re.S)
    return text.strip()


def strip_markdown_fence(text: str) -> str:
    text = remove_think_blocks(text)
    text = str(text or "").strip()

    fence_match = re.search(
        r"```(?:text|plaintext|json)?\s*(.*?)\s*```",
        text,
        flags=re.I | re.S,
    )
    if fence_match:
        return fence_match.group(1).strip()

    text = re.sub(r"^```(?:text|plaintext|json)?\s*", "", text, flags=re.I).strip()
    text = re.sub(r"\s*```$", "", text).strip()
    return text


def clean_planner_markdown(text: str) -> str:
    text = remove_think_blocks(text)
    text = str(text or "").strip()

    text = re.sub(r"(?im)^\s*\*\*(ACTION\s*:)\*\*\s*$", r"\1", text)
    text = re.sub(r"(?im)^\s*\*\*(ROLE_COUNT\s*:)\*\*\s*$", r"\1", text)
    text = re.sub(r"(?im)^\s*\*\*(PLANNING_REASONING\s*:)\*\*\s*$", r"\1", text)
    text = re.sub(r"(?im)^\s*\*\*(FINAL_SOURCES\s*:)\*\*\s*$", r"\1", text)
    text = re.sub(r"(?im)^\s*\*\*(SOURCES?\s*:)\*\*\s*$", r"\1", text)
    text = re.sub(r"(?im)^\s*\*\*(SOURCE_ROLE_NAMES\s*:)\*\*\s*$", r"\1", text)
    text = re.sub(r"(?im)^\s*\*\*(INSTRUCTION\s*:)\*\*\s*$", r"\1", text)
    text = re.sub(r"(?im)^\s*\*\*(ROLE\s+\d+\s*[:\-]\s*.+?)\*\*\s*$", r"\1", text)
    text = re.sub(r"(?m)^\s*---+\s*$", "", text)

    return text.strip()


def normalize_key(text: str) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"[\s_\-]+", "", text)
    return text


def extract_json_str(text: str) -> Optional[str]:
    if not text:
        return None

    text = str(text or "").strip()

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

    if text.startswith("{") and text.endswith("}"):
        return text

    start_positions = [m.start() for m in re.finditer(r"\{", text)]
    for start in start_positions:
        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        json.loads(candidate)
                        return candidate
                    except Exception:
                        break

    return None


def deduplicate_role_names(roles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: Dict[str, int] = {}
    out = []

    for role in roles:
        role = dict(role)
        raw = str(role.get("role_name", "")).strip() or "UnnamedRole"
        base = re.sub(r"\s+", "_", raw)
        key = base.lower()

        seen[key] = seen.get(key, 0) + 1
        role["role_name"] = base if seen[key] == 1 else f"{base}_{seen[key]}"

        out.append(role)

    return out


from difflib import SequenceMatcher


def clean_source_item(item: str) -> str:
    """
    Clean common model-generated source wrappers:
    - ROLE 1: Name
    - [Role]: Name
    - Source: Name
    - "Name"
    """
    item = str(item or "").strip()

    item = re.sub(r"^\s*[-*]\s*", "", item)
    item = re.sub(r"^\s*\d+[\).\s-]+", "", item)

    item = re.sub(r"(?i)^\s*\[?\s*role\s*\]?\s*[:：]\s*", "", item)
    item = re.sub(r"(?i)^\s*role\s+\d+\s*[:：\-]\s*", "", item)
    item = re.sub(r"(?i)^\s*source\s*[:：]\s*", "", item)
    item = re.sub(r"(?i)^\s*sources\s*[:：]\s*", "", item)

    item = item.strip().strip("\"'`")
    return item.strip()


def match_one_source_name(
    item: str,
    allowed_source_names: List[str],
    fuzzy_threshold: float = 0.88,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Return:
      matched_name, error

    Matching order:
    1. exact
    2. case-insensitive
    3. normalized key: remove spaces / underscores / hyphens
    4. unique substring normalized match
    5. conservative fuzzy match

    If ambiguous or unmatched, return error.
    """
    item = clean_source_item(item)

    if not item:
        return None, "EMPTY_ITEM"

    exact = {name: name for name in allowed_source_names}
    lower = {name.lower(): name for name in allowed_source_names}
    normed = {normalize_key(name): name for name in allowed_source_names}

    if item in exact:
        return exact[item], None

    if item.lower() in lower:
        return lower[item.lower()], None

    item_norm = normalize_key(item)
    if item_norm in normed:
        return normed[item_norm], None

    substring_matches = []
    for name in allowed_source_names:
        name_norm = normalize_key(name)
        if item_norm and (item_norm in name_norm or name_norm in item_norm):
            substring_matches.append(name)

    substring_matches = list(dict.fromkeys(substring_matches))
    if len(substring_matches) == 1:
        return substring_matches[0], None
    if len(substring_matches) > 1:
        return None, f"AMBIGUOUS_SOURCE:{item}"

    scored = []
    for name in allowed_source_names:
        score = SequenceMatcher(None, item_norm, normalize_key(name)).ratio()
        scored.append((score, name))

    scored.sort(reverse=True, key=lambda x: x[0])

    if scored and scored[0][0] >= fuzzy_threshold:
        if len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.04:
            return scored[0][1], None
        return None, f"AMBIGUOUS_FUZZY_SOURCE:{item}"

    return None, f"UNKNOWN_SOURCE:{item}"


def parse_source_names_strict(
    source_raw: str,
    allowed_source_names: Optional[List[str]] = None,
    allow_empty: bool = False,
) -> Tuple[List[str], bool, List[str]]:
    """
    Robust but still strict source parser.

    Return:
      sources: matched previous role names
      valid: False if ALL / NONE / unknown / ambiguous / no valid source
             or if empty while allow_empty is False
      invalid_items: unmatched or ambiguous source strings

    Key point:
      Minor formatting differences are tolerated, but unmatched or ambiguous
      sources still make the whole Planner output invalid.
    """
    allowed_source_names = allowed_source_names or []
    source_raw = str(source_raw or "").strip()

    if not allowed_source_names:
        return [], True, []

    if not source_raw:
        return [], bool(allow_empty), [] if allow_empty else ["EMPTY_SOURCE"]

    upper = source_raw.upper().strip()

    if upper in ["ALL", "ALL_PREVIOUS", "ALL_PREVIOUS_ROLES", "ALL ROLES", "ALL SOURCES"]:
        return [], False, [source_raw]

    if upper in ["NONE", "NULL", "N/A"]:
        return [], False, [source_raw]

    raw = source_raw.replace("[", "").replace("]", "")
    raw = raw.replace("，", ",").replace("；", ";")

    pieces = re.split(r"[,;|\n]+", raw)

    selected = []
    invalid_items = []

    for piece in pieces:
        item = clean_source_item(piece)
        if not item:
            continue

        matched, error = match_one_source_name(
            item=item,
            allowed_source_names=allowed_source_names,
        )

        if matched is None:
            invalid_items.append(error or item)
        else:
            selected.append(matched)

    deduped = []
    seen = set()
    for name in selected:
        if name not in seen:
            deduped.append(name)
            seen.add(name)

    if invalid_items:
        return deduped, False, invalid_items

    if not deduped:
        return [], bool(allow_empty), [] if allow_empty else ["NO_VALID_SOURCE"]

    return deduped, True, []


def load_json_object_from_text(text: str) -> Optional[Dict[str, Any]]:
    text = strip_markdown_fence(remove_think_blocks(text))
    json_str = extract_json_str(text)

    if json_str is None:
        return None

    try:
        obj = json.loads(json_str)
    except Exception:
        try:
            repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", json_str)
            obj = json.loads(repaired)
        except Exception:
            return None

    if not isinstance(obj, dict):
        return None

    return obj


def get_json_field(obj: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
    for key in keys:
        if key in obj:
            return obj[key]
    return default


def source_value_to_raw(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(x).strip() for x in value if str(x).strip())
    return str(value or "").strip()


def json_structure_status(text: str) -> Dict[str, Any]:
    """
    Lightweight JSON-shape inspection for diagnostics. This does not validate
    schema; it only tells us whether the model likely emitted an incomplete
    JSON object or ended inside a string.
    """
    text = strip_markdown_fence(remove_think_blocks(text))
    text = str(text or "").strip()

    stack: List[Tuple[str, int]] = []
    in_string = False
    escape = False
    mismatch = ""

    for idx, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append((ch, idx))
        elif ch in "}]":
            if not stack:
                mismatch = f"EXTRA_CLOSE:{ch}@{idx}"
                break
            opener, opener_idx = stack.pop()
            if (opener, ch) not in [("{", "}"), ("[", "]")]:
                mismatch = f"MISMATCH:{opener}@{opener_idx}->{ch}@{idx}"
                break

    return {
        "starts_with_json_object": text.startswith("{"),
        "ends_with_json_object": text.endswith("}"),
        "in_string": bool(in_string),
        "unclosed_delimiters": len(stack),
        "last_unclosed": stack[-3:] if stack else [],
        "mismatch": mismatch,
    }


def load_json_object_for_diagnostic(text: str) -> Tuple[Optional[Dict[str, Any]], str, str]:
    """
    Return (obj, json_source, error). Unlike load_json_object_from_text, this
    keeps the parse error so invalid planner logs explain the failure mode.
    """
    cleaned = strip_markdown_fence(remove_think_blocks(text))
    cleaned = str(cleaned or "").strip()

    json_str = extract_json_str(cleaned)
    json_source = "balanced_extract"

    if json_str is None:
        if not cleaned:
            return None, "none", "EMPTY_OUTPUT"
        if cleaned.startswith("{"):
            json_str = cleaned
            json_source = "whole_output_unbalanced"
        else:
            return None, "none", "NO_JSON_OBJECT_FOUND"

    try:
        obj = json.loads(json_str)
    except Exception as e:
        try:
            repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", json_str)
            obj = json.loads(repaired)
            json_source += "_repaired_backslashes"
        except Exception:
            return None, json_source, f"JSON_PARSE_ERROR:{e}"

    if not isinstance(obj, dict):
        return None, json_source, f"JSON_NOT_OBJECT:{type(obj).__name__}"

    return obj, json_source, ""


def diagnose_init_planner_failure(
    text: str,
    max_width: int = 5,
    result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result = result or {}
    max_tokens = int(result.get("max_tokens", 0) or 0)
    completion_tokens = int(result.get("completion_tokens", 0) or 0)
    finish_reason = str(result.get("finish_reason", "") or "").strip().lower()
    completion_ratio = (
        completion_tokens / max(1, max_tokens)
        if max_tokens > 0
        else 0.0
    )
    possibly_truncated = bool(
        finish_reason == "length"
        or (max_tokens > 0 and completion_tokens > 0 and completion_ratio >= 0.95)
    )

    obj, json_source, error = load_json_object_for_diagnostic(text)
    structure = json_structure_status(text)

    diagnostic: Dict[str, Any] = {
        "reason": "",
        "detail": "",
        "json_source": json_source,
        "json_structure": structure,
        "generation": {
            "finish_reason": finish_reason,
            "completion_tokens": completion_tokens,
            "max_tokens": max_tokens,
            "completion_ratio": round(completion_ratio, 4),
            "possibly_truncated": possibly_truncated,
        },
    }

    if error:
        if possibly_truncated or structure.get("unclosed_delimiters") or structure.get("in_string"):
            diagnostic["reason"] = "POSSIBLY_TRUNCATED_JSON"
        else:
            diagnostic["reason"] = error.split(":", 1)[0]
        diagnostic["detail"] = error
        return diagnostic

    top_level_keys = sorted(str(k) for k in obj.keys())
    diagnostic["top_level_keys"] = top_level_keys

    roles_raw = get_json_field(obj, ["agent_roles", "roles"], [])
    if not isinstance(roles_raw, list) or not roles_raw:
        diagnostic["reason"] = "INIT_MISSING_AGENT_ROLES"
        diagnostic["detail"] = "INIT JSON must contain a non-empty agent_roles list."
        return diagnostic

    if len(roles_raw) < 1 or len(roles_raw) > max_width:
        diagnostic["reason"] = "INIT_ROLE_COUNT_OUT_OF_RANGE"
        diagnostic["detail"] = f"agent_roles length must be between 1 and {max_width}; got {len(roles_raw)}."
        return diagnostic

    for role_idx, role in enumerate(roles_raw):
        if not isinstance(role, dict):
            diagnostic["reason"] = "INIT_ROLE_NOT_OBJECT"
            diagnostic["detail"] = f"agent_roles[{role_idx}] must be an object; got {type(role).__name__}."
            return diagnostic

        role_name = str(get_json_field(role, ["role_name", "name"], "")).strip()
        instruction_prompt = str(get_json_field(role, ["instruction_prompt", "instruction"], "")).strip()
        if not role_name or not instruction_prompt:
            diagnostic["reason"] = "INIT_ROLE_MISSING_NAME_OR_INSTRUCTION"
            diagnostic["detail"] = (
                f"agent_roles[{role_idx}] is missing role_name or instruction_prompt."
            )
            return diagnostic

    diagnostic["reason"] = "UNKNOWN_INIT_PARSE_FAILURE"
    diagnostic["detail"] = "JSON looked like valid INIT output but strict parser still rejected it."
    return diagnostic


def diagnose_adaptive_planner_failure(
    text: str,
    allowed_source_names: Optional[List[str]] = None,
    max_width: int = 5,
    result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    allowed_source_names = allowed_source_names or []
    result = result or {}
    max_tokens = int(result.get("max_tokens", 0) or 0)
    completion_tokens = int(result.get("completion_tokens", 0) or 0)
    finish_reason = str(result.get("finish_reason", "") or "").strip().lower()
    completion_ratio = (
        completion_tokens / max(1, max_tokens)
        if max_tokens > 0
        else 0.0
    )
    possibly_truncated = bool(
        finish_reason == "length"
        or (max_tokens > 0 and completion_tokens > 0 and completion_ratio >= 0.95)
    )

    obj, json_source, error = load_json_object_for_diagnostic(text)
    structure = json_structure_status(text)

    diagnostic: Dict[str, Any] = {
        "reason": "",
        "detail": "",
        "json_source": json_source,
        "json_structure": structure,
        "generation": {
            "finish_reason": finish_reason,
            "completion_tokens": completion_tokens,
            "max_tokens": max_tokens,
            "completion_ratio": round(completion_ratio, 4),
            "possibly_truncated": possibly_truncated,
        },
    }

    if error:
        if possibly_truncated or structure.get("unclosed_delimiters") or structure.get("in_string"):
            diagnostic["reason"] = "POSSIBLY_TRUNCATED_JSON"
        else:
            diagnostic["reason"] = error.split(":", 1)[0]
        diagnostic["detail"] = error
        return diagnostic

    top_level_keys = sorted(str(k) for k in obj.keys())
    diagnostic["top_level_keys"] = top_level_keys

    action = str(obj.get("action", "")).strip().upper()
    if action not in ["FINALIZE", "EXPAND"]:
        diagnostic["reason"] = "MISSING_OR_INVALID_ACTION"
        diagnostic["detail"] = (
            "Adaptive JSON must contain action='FINALIZE' or action='EXPAND'; "
            f"got {obj.get('action', None)!r}."
        )
        return diagnostic

    if action == "FINALIZE":
        roles_raw = get_json_field(obj, ["agent_roles", "roles"], [])
        if roles_raw not in ([], None):
            diagnostic["reason"] = "FINALIZE_AGENT_ROLES_NOT_EMPTY"
            diagnostic["detail"] = "For action='FINALIZE', agent_roles must be []."
            return diagnostic

        source_value = get_json_field(
            obj,
            ["final_source_role_names", "final_sources", "final_source_names", "sources"],
            [],
        )
        source_raw = source_value_to_raw(source_value)
        _, source_valid, invalid_sources = parse_source_names_strict(
            source_raw=source_raw,
            allowed_source_names=allowed_source_names,
        )
        if not source_valid:
            diagnostic["reason"] = "FINALIZE_INVALID_FINAL_SOURCES"
            diagnostic["detail"] = (
                f"final_source_role_names={source_raw!r} did not match available sources; "
                f"invalid={invalid_sources}."
            )
            diagnostic["available_source_names"] = allowed_source_names
            return diagnostic

        diagnostic["reason"] = "UNKNOWN_FINALIZE_PARSE_FAILURE"
        diagnostic["detail"] = "JSON looked like FINALIZE but strict parser still rejected it."
        return diagnostic

    final_source_value = get_json_field(
        obj,
        ["final_source_role_names", "final_sources", "final_source_names"],
        [],
    )
    final_source_raw = source_value_to_raw(final_source_value)
    if final_source_raw.strip():
        diagnostic["reason"] = "EXPAND_FINAL_SOURCES_NOT_EMPTY"
        diagnostic["detail"] = "For action='EXPAND', final_source_role_names must be []."
        return diagnostic

    roles_raw = get_json_field(obj, ["agent_roles", "roles"], [])
    if not isinstance(roles_raw, list) or not roles_raw:
        diagnostic["reason"] = "EXPAND_MISSING_AGENT_ROLES"
        diagnostic["detail"] = "For action='EXPAND', agent_roles must be a non-empty list."
        return diagnostic

    if len(roles_raw) < 1 or len(roles_raw) > max_width:
        diagnostic["reason"] = "EXPAND_ROLE_COUNT_OUT_OF_RANGE"
        diagnostic["detail"] = f"agent_roles length must be between 1 and {max_width}; got {len(roles_raw)}."
        return diagnostic

    for role_idx, role in enumerate(roles_raw):
        if not isinstance(role, dict):
            diagnostic["reason"] = "EXPAND_ROLE_NOT_OBJECT"
            diagnostic["detail"] = f"agent_roles[{role_idx}] must be an object; got {type(role).__name__}."
            return diagnostic

        role_name = str(get_json_field(role, ["role_name", "name"], "")).strip()
        instruction_prompt = str(get_json_field(role, ["instruction_prompt", "instruction"], "")).strip()
        if not role_name or not instruction_prompt:
            diagnostic["reason"] = "EXPAND_ROLE_MISSING_NAME_OR_INSTRUCTION"
            diagnostic["detail"] = (
                f"agent_roles[{role_idx}] is missing role_name or instruction_prompt."
            )
            return diagnostic

        source_value = get_json_field(
            role,
            ["source_role_names", "sources", "source_names", "source_role_name"],
            [],
        )
        source_raw = source_value_to_raw(source_value)
        _, source_valid, invalid_sources = parse_source_names_strict(
            source_raw=source_raw,
            allowed_source_names=allowed_source_names,
        )
        if not source_valid:
            diagnostic["reason"] = "EXPAND_ROLE_INVALID_SOURCES"
            diagnostic["detail"] = (
                f"agent_roles[{role_idx}] role={role_name!r} source_role_names={source_raw!r} "
                f"did not match available sources; invalid={invalid_sources}."
            )
            diagnostic["available_source_names"] = allowed_source_names
            return diagnostic

    diagnostic["reason"] = "UNKNOWN_EXPAND_PARSE_FAILURE"
    diagnostic["detail"] = "JSON looked like EXPAND but strict parser still rejected it."
    return diagnostic


def parse_init_planner_json(
    text: str,
    max_width: int = 5,
    strict_role_count: bool = True,  # retained as part of the parser interface
) -> Optional[Dict[str, Any]]:
    obj = load_json_object_from_text(text)
    if obj is None:
        return None

    roles_raw = get_json_field(obj, ["agent_roles", "roles"], [])
    if not isinstance(roles_raw, list) or not roles_raw:
        return None

    if len(roles_raw) < 1 or len(roles_raw) > max_width:
        return None

    cleaned_roles = []

    for role in roles_raw:
        if not isinstance(role, dict):
            return None

        role_name = str(
            get_json_field(role, ["role_name", "name"], "")
        ).strip()

        instruction_prompt = str(
            get_json_field(role, ["instruction_prompt", "instruction"], "")
        ).strip()

        if not role_name or not instruction_prompt:
            return None

        cleaned_roles.append({
            "role_name": role_name,
            "instruction_prompt": instruction_prompt,
        })

    planning_reasoning = str(
        obj.get("planning_reason", obj.get("planning_reasoning", ""))
    ).strip()
    if not planning_reasoning:
        planning_reasoning = "These roles cover the necessary reasoning needs without redundant work."

    return {
        "planning_reason": planning_reasoning,
        "planning_reasoning": planning_reasoning,
        "agent_roles": deduplicate_role_names(cleaned_roles),
    }


def parse_adaptive_planner_json(
    text: str,
    allowed_source_names: Optional[List[str]] = None,
    max_width: int = 5,
    strict_role_count: bool = True,  # retained as part of the parser interface
    ignore_source_routing: bool = False,
) -> Optional[Dict[str, Any]]:
    allowed_source_names = allowed_source_names or []

    obj = load_json_object_from_text(text)
    if obj is None:
        return None

    action = str(obj.get("action", "")).strip().upper()
    if action not in ["FINALIZE", "EXPAND"]:
        return None

    planning_reasoning = str(
        obj.get("planning_reason", obj.get("planning_reasoning", ""))
    ).strip()
    if not planning_reasoning:
        planning_reasoning = (
            "A brief pre-decision analysis of whether the current-layer outputs are sufficient, "
            "and what action is needed next."
        )

    if action == "FINALIZE":
        roles_raw = get_json_field(obj, ["agent_roles", "roles"], [])
        if roles_raw not in ([], None):
            return None

        source_value = get_json_field(
            obj,
            ["final_source_role_names", "final_sources", "final_source_names", "sources"],
            [],
        )
        source_raw = source_value_to_raw(source_value)

        if ignore_source_routing:
            final_sources = list(allowed_source_names)
        else:
            final_sources, source_valid, invalid_sources = parse_source_names_strict(
                source_raw=source_raw,
                allowed_source_names=allowed_source_names,
            )

            if not source_valid:
                cprint(
                    f"[WARNING] Invalid JSON final_source_role_names. raw={source_raw!r}, invalid={invalid_sources}, allowed={allowed_source_names}",
                    color="red",
                )
                return None

        return {
            "action": "FINALIZE",
            "planning_reason": planning_reasoning,
            "planning_reasoning": planning_reasoning,
            "final_source_role_names": final_sources,
            "agent_roles": [],
            "raw_text": str(text or ""),
        }

    # action == EXPAND
    final_source_value = get_json_field(
        obj,
        ["final_source_role_names", "final_sources", "final_source_names"],
        [],
    )
    final_source_raw = source_value_to_raw(final_source_value)
    if not ignore_source_routing and final_source_raw.strip():
        return None

    roles_raw = get_json_field(obj, ["agent_roles", "roles"], [])
    if not isinstance(roles_raw, list) or not roles_raw:
        return None

    if len(roles_raw) < 1 or len(roles_raw) > max_width:
        return None

    cleaned_roles = []

    for role in roles_raw:
        if not isinstance(role, dict):
            return None

        role_name = str(
            get_json_field(role, ["role_name", "name"], "")
        ).strip()

        instruction_prompt = str(
            get_json_field(role, ["instruction_prompt", "instruction"], "")
        ).strip()

        if not role_name or not instruction_prompt:
            return None

        source_value = get_json_field(
            role,
            ["source_role_names", "sources", "source_names", "source_role_name"],
            [],
        )
        source_raw = source_value_to_raw(source_value)

        if ignore_source_routing:
            source_names = list(allowed_source_names)
        else:
            source_names, source_valid, invalid_sources = parse_source_names_strict(
                source_raw=source_raw,
                allowed_source_names=allowed_source_names,
            )

            if not source_valid:
                cprint(
                    f"[WARNING] Invalid JSON source_role_names. role={role_name!r}, raw={source_raw!r}, invalid={invalid_sources}, allowed={allowed_source_names}",
                    color="red",
                )
                return None

        cleaned_roles.append({
            "role_name": role_name,
            "source_role_names": source_names,
            "instruction_prompt": instruction_prompt,
        })

    return {
        "action": "EXPAND",
        "planning_reason": planning_reasoning,
        "planning_reasoning": planning_reasoning,
        "agent_roles": deduplicate_role_names(cleaned_roles),
        "raw_text": str(text or ""),
    }


def parse_planner_role_text(
    text: str,
    max_width: int = 5,
    require_sources: bool = False,
    allowed_source_names: Optional[List[str]] = None,
    strict_role_count: bool = True,
) -> Optional[Dict[str, Any]]:
    text = strip_markdown_fence(text)
    text = clean_planner_markdown(text)

    if not text:
        return None

    role_matches = list(
        re.finditer(
            r"(?im)^(?:\[\s*)?ROLE\s+(\d+)(?:\s*\])?\s*[:\-]\s*(.+?)\s*$",
            text,
        )
    )

    if not role_matches:
        return None

    if len(role_matches) > max_width:
        return None

    role_count_match = re.search(r"(?im)^ROLE_COUNT\s*:\s*(\d+)\s*$", text)

    if strict_role_count:
        if not role_count_match:
            return None
        declared_count = int(role_count_match.group(1))
        if declared_count < 1 or declared_count > max_width:
            return None
        if declared_count != len(role_matches):
            return None

    planning_reasoning_match = re.search(
        r"(?ims)^PLANNING_REASON(?:ING)?\s*:\s*(.*?)(?=^ROLE_COUNT\s*:|^ROLE\s+\d+\s*[:\-]|\Z)",
        text,
    )
    planning_reasoning = planning_reasoning_match.group(1).strip() if planning_reasoning_match else ""

    if not planning_reasoning:
        planning_reasoning = "These roles cover the necessary reasoning needs without redundant work."

    roles = []

    for idx, match in enumerate(role_matches):
        role_name = match.group(2).strip()
        start = match.end()
        end = role_matches[idx + 1].start() if idx + 1 < len(role_matches) else len(text)
        block = text[start:end].strip()

        instr_match = re.search(r"(?ims)^INSTRUCTION\s*:\s*(.*)$", block)

        if not role_name or not instr_match:
            return None

        instruction = instr_match.group(1).strip()
        instruction = re.sub(r"\n\s*---+\s*$", "", instruction).strip()

        if not instruction:
            return None

        obj = {
            "role_name": role_name,
            "instruction_prompt": instruction,
        }

        if require_sources:
            source_match = re.search(
                r"(?ims)^(?:SOURCES?|SOURCE_ROLE_NAMES)\s*:\s*(.*?)(?=^INSTRUCTION\s*:|\Z)",
                block,
            )
            source_raw = source_match.group(1).strip() if source_match else ""

            source_names, source_valid, invalid_sources = parse_source_names_strict(
                source_raw=source_raw,
                allowed_source_names=allowed_source_names,
            )

            if not source_valid:
                cprint(
                    f"[WARNING] Invalid SOURCES. raw={source_raw!r}, invalid={invalid_sources}, allowed={allowed_source_names}",
                    color="red",
                )
                return None

            obj["source_role_names"] = source_names

        roles.append(obj)

    roles = deduplicate_role_names(roles)

    if not roles:
        return None

    return {
        "planning_reason": planning_reasoning,
        "planning_reasoning": planning_reasoning,
        "agent_roles": roles,
    }


def parse_role_list_planner_json(
    text: str,
    require_sources: bool = False,
    allowed_source_names: Optional[List[str]] = None,
    max_width: int = 5,
) -> Optional[Dict[str, Any]]:
    obj = load_json_object_from_text(text)
    if obj is None:
        return None

    roles = obj.get("agent_roles", [])
    if not isinstance(roles, list) or not roles:
        return None

    if len(roles) > max_width:
        return None

    cleaned_roles = []

    for role in roles:
        if not isinstance(role, dict):
            return None

        role_name = str(role.get("role_name", "")).strip()
        instruction_prompt = str(role.get("instruction_prompt", "")).strip()

        if not role_name or not instruction_prompt:
            return None

        cleaned = {
            "role_name": role_name,
            "instruction_prompt": instruction_prompt,
        }

        if require_sources:
            src = role.get("source_role_names", role.get("sources", []))

            if isinstance(src, list):
                source_raw = ", ".join(str(x).strip() for x in src if str(x).strip())
            else:
                source_raw = str(src or "")

            source_names, source_valid, invalid_sources = parse_source_names_strict(
                source_raw=source_raw,
                allowed_source_names=allowed_source_names,
            )

            if not source_valid:
                cprint(
                    f"[WARNING] Invalid JSON source_role_names. raw={source_raw!r}, invalid={invalid_sources}, allowed={allowed_source_names}",
                    color="red",
                )
                return None

            cleaned["source_role_names"] = source_names

        cleaned_roles.append(cleaned)

    return {
        "planning_reason": str(
            obj.get("planning_reason", obj.get("planning_reasoning", ""))
        ).strip(),
        "planning_reasoning": str(
            obj.get("planning_reason", obj.get("planning_reasoning", ""))
        ).strip(),
        "agent_roles": deduplicate_role_names(cleaned_roles),
    }


def parse_init_planner_output(
    text: str,
    max_width: int = 5,
) -> Optional[Dict[str, Any]]:
    parsed = parse_init_planner_json(
        text=text,
        max_width=max_width,
        strict_role_count=True,
    )
    if parsed is not None:
        return parsed

    # Backward compatibility for old plaintext outputs.
    parsed = parse_planner_role_text(
        text=text,
        max_width=max_width,
        require_sources=False,
        strict_role_count=True,
    )
    if parsed is not None:
        return parsed

    return parse_role_list_planner_json(
        text=text,
        require_sources=False,
        max_width=max_width,
    )


def parse_adaptive_planner_output(
    text: str,
    allowed_source_names: Optional[List[str]] = None,
    max_width: int = 5,
    ignore_source_routing: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Strict Adaptive Planner parser.

    Prefer JSON format.
    If SOURCES / FINAL_SOURCES contains unmatched previous role names,
    return None so the caller can retry.
    """
    raw_text = str(text or "")

    parsed_json = parse_adaptive_planner_json(
        text=raw_text,
        allowed_source_names=allowed_source_names,
        max_width=max_width,
        strict_role_count=True,
        ignore_source_routing=ignore_source_routing,
    )
    if parsed_json is not None:
        return parsed_json

    # Backward compatibility for old plaintext outputs.
    cleaned = clean_planner_markdown(strip_markdown_fence(raw_text))

    if not cleaned:
        return None

    action_match = re.search(
        r"(?im)^ACTION\s*:\s*(FINALIZE|EXPAND)\s*$",
        cleaned,
    )

    if action_match:
        action = action_match.group(1).upper()
    else:
        if re.search(r"(?im)^ROLE\s+\d+\s*[:\-]", cleaned):
            action = "EXPAND"
        elif "FINALIZE" in cleaned.upper() and not re.search(r"(?im)^ROLE\s+\d+\s*[:\-]", cleaned):
            action = "FINALIZE"
        else:
            return None

    planning_reasoning_match = re.search(
        r"(?ims)^PLANNING_REASON(?:ING)?\s*:\s*(.*?)(?=^ACTION\s*:|^FINAL_SOURCES\s*:|^ROLE_COUNT\s*:|^ROLE\s+\d+\s*[:\-]|\Z)",
        cleaned,
    )
    planning_reasoning = planning_reasoning_match.group(1).strip() if planning_reasoning_match else ""

    if not planning_reasoning:
        planning_reasoning = "The adaptive planner selected the next action based on current-layer sufficiency."

    if action == "FINALIZE":
        source_match = re.search(
            r"(?ims)^FINAL_SOURCES\s*:\s*(.*?)(?=^ROLE_COUNT\s*:|^ROLE\s+\d+\s*[:\-]|\Z)",
            cleaned,
        )
        source_raw = source_match.group(1).strip() if source_match else ""

        if ignore_source_routing:
            final_sources = list(allowed_source_names or [])
        else:
            final_sources, source_valid, invalid_sources = parse_source_names_strict(
                source_raw=source_raw,
                allowed_source_names=allowed_source_names,
            )

            if not source_valid:
                cprint(
                    f"[WARNING] Invalid FINAL_SOURCES. raw={source_raw!r}, invalid={invalid_sources}, allowed={allowed_source_names}",
                    color="red",
                )
                return None

        return {
            "action": "FINALIZE",
            "planning_reason": planning_reasoning,
            "planning_reasoning": planning_reasoning,
            "final_source_role_names": final_sources,
            "agent_roles": [],
            "raw_text": raw_text,
        }

    parsed_roles = parse_planner_role_text(
        text=cleaned,
        max_width=max_width,
        require_sources=not ignore_source_routing,
        allowed_source_names=allowed_source_names,
        strict_role_count=True,
    )

    if parsed_roles is None:
        parsed_roles = parse_role_list_planner_json(
            text=cleaned,
            require_sources=not ignore_source_routing,
            allowed_source_names=allowed_source_names,
            max_width=max_width,
        )

    if parsed_roles is None:
        return None

    parsed_roles["action"] = "EXPAND"
    parsed_roles["planning_reason"] = planning_reasoning
    parsed_roles["planning_reasoning"] = planning_reasoning
    parsed_roles["raw_text"] = raw_text
    if ignore_source_routing:
        for role in parsed_roles.get("agent_roles", []) or []:
            role["source_role_names"] = list(allowed_source_names or [])

    return parsed_roles


def planner_dict_to_text(parsed: Dict[str, Any], include_sources: bool = False) -> str:
    roles = parsed.get("agent_roles", []) or []

    planning_reasoning = str(
        parsed.get("planning_reason", parsed.get("planning_reasoning", ""))
    ).strip()
    if not planning_reasoning:
        planning_reasoning = "These roles cover the necessary reasoning needs without redundant work."

    obj: Dict[str, Any] = {
        "planning_reason": planning_reasoning,
        "agent_roles": [],
    }

    for idx, role in enumerate(roles, start=1):
        role_name = str(role.get("role_name", f"Role_{idx}")).strip()
        instruction = str(role.get("instruction_prompt", "")).strip()

        role_obj: Dict[str, Any] = {
            "role_name": role_name,
            "instruction_prompt": instruction,
        }

        if include_sources:
            sources = role.get("source_role_names", []) or []
            role_obj["source_role_names"] = [str(x) for x in sources]

        obj["agent_roles"].append(role_obj)

    return json.dumps(obj, ensure_ascii=False, indent=2)


def adaptive_planner_dict_to_text(parsed: Dict[str, Any]) -> str:
    action = str(parsed.get("action", "EXPAND")).strip().upper()

    planning_reasoning = str(
        parsed.get("planning_reason", parsed.get("planning_reasoning", ""))
    ).strip()
    if not planning_reasoning:
        planning_reasoning = (
            "A brief pre-decision analysis of whether the current-layer outputs are sufficient, "
            "and what action is needed next."
        )

    if action == "FINALIZE":
        obj = {
            "planning_reason": planning_reasoning,
            "action": "FINALIZE",
            "final_source_role_names": [
                str(x) for x in (parsed.get("final_source_role_names", []) or [])
            ],
            "agent_roles": [],
        }
        return json.dumps(obj, ensure_ascii=False, indent=2)

    roles = parsed.get("agent_roles", []) or []

    obj = {
        "planning_reason": planning_reasoning,
        "action": "EXPAND",
        "final_source_role_names": [],
        "agent_roles": [],
    }

    for idx, role in enumerate(roles, start=1):
        role_obj = {
            "role_name": str(role.get("role_name", f"Role_{idx}")).strip(),
            "source_role_names": [
                str(x) for x in (role.get("source_role_names", []) or [])
            ],
            "instruction_prompt": str(role.get("instruction_prompt", "")).strip(),
        }
        obj["agent_roles"].append(role_obj)

    return json.dumps(obj, ensure_ascii=False, indent=2)


def canonicalize_planner_output(text: str) -> str:
    text = str(text or "").strip()
    text = strip_markdown_fence(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ============================================================
# Prompts
# ============================================================


def render_prompt_template(template: str, replacements: Dict[str, Any]) -> str:
    rendered = template
    for key, value in replacements.items():
        rendered = rendered.replace(f"__{key}__", str(value))
    return rendered


def build_init_prompt(
    task_text: str,
    max_width: int = 5,
) -> str:
    return render_prompt_template(
        INIT_PROMPT_TEMPLATE,
        {
            "TASK_TEXT": task_text,
            "MAX_WIDTH": int(max_width),
        },
    )


def build_expand_prompt(
    task_text: str,
    previous_layer_outputs: List[Dict[str, Any]],
    layer_index: int,
    max_width: int = 5,
) -> str:
    prev_text_blocks = []
    prev_role_names = []

    for item in previous_layer_outputs:
        role_name = item.get("role_name", "UnknownRole")
        output = item.get("output", "")
        prev_role_names.append(role_name)
        prev_text_blocks.append(
            "[BEGIN SOURCE]\n"
            f"[Source Role]: {role_name}\n"
            "[Source Output]:\n"
            f"{output}\n"
            "[END SOURCE]\n"
        )

    return render_prompt_template(
        EXPAND_PROMPT_TEMPLATE,
        {
            "TASK_TEXT": task_text,
            "LAYER_INDEX": int(layer_index),
            "AVAILABLE_SOURCES": ", ".join(prev_role_names),
            "AVAILABLE_SOURCE_ROLES": "\n".join(f"- {name}" for name in prev_role_names),
            "SOURCE_OUTPUTS": "\n".join(prev_text_blocks),
            "MAX_WIDTH": int(max_width),
        },
    )


def build_worker_user_prompt(
    task_text: str,
    inbox_text: str,
) -> str:
    if inbox_text.strip():
        return (
            f"Task:\n{task_text}\n\n"
            f"Inputs from previous layer:\n{inbox_text}\n"
        )

    return (
        f"Task:\n{task_text}\n"
    )


def build_generator_prompt(
    task_text: str,
    final_layer_outputs: List[Dict[str, Any]],
) -> str:
    return build_answer_generator_prompt(
        task_text=task_text,
        final_layer_outputs=final_layer_outputs,
        benchmark_name="general",
        benchmark_requirements=[],
        final_line_format="[ANSWER]: <final answer>",
    )


# ============================================================
# Printing helpers
# ============================================================

def print_layer_outputs(layer_index: int, layer_outputs: List[Dict[str, Any]]) -> None:
    cprint(f"\n========== Layer {layer_index} Agent Outputs ==========")
    for i, item in enumerate(layer_outputs):
        role_name = item.get("role_name", f"Role_{i}")
        output = item.get("output", "")
        total_tokens = item.get("total_tokens", 0)

        cprint(f"\n[Agent {i}] {role_name} | tokens={total_tokens}", color="yellow")
        print(short_text(output))
    cprint("=" * 60, color="cyan")


def make_worker_trace_layer(
    layer_index: int,
    layer_outputs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Return a JSON-serializable snapshot of one executed worker layer."""
    return {
        "layer_index": int(layer_index),
        "workers": [
            dict(item)
            for item in layer_outputs
            if isinstance(item, dict)
        ],
    }


def print_planner_roles(stage: str, layer_index: int, parsed: Dict[str, Any]) -> None:
    cprint(f"\n========== Planner {stage} -> Layer {layer_index} ==========")

    action = parsed.get("action", "")
    if action:
        print(f"[Action] {action}")

    planning_reasoning = parsed.get("planning_reason", parsed.get("planning_reasoning", ""))
    if planning_reasoning:
        print(f"[Planning_reason] {planning_reasoning}")

    if str(action).upper() == "FINALIZE":
        print(f"[Final Sources] {parsed.get('final_source_role_names', [])}")
        cprint("=" * 60, color="green")
        return

    roles = parsed.get("agent_roles", [])
    for i, role in enumerate(roles):
        print(f"\n[Role {i}] {role.get('role_name', '')}")
        if "source_role_names" in role:
            print(f"Sources: {role.get('source_role_names', [])}")
        print(f"Instruction: {role.get('instruction_prompt', '')}")

    cprint("=" * 60, color="green")


def print_final_answer(pred_answer: Any, raw_generator_output: str, total_tokens: int) -> None:
    cprint("\n========== Final Generator Output ==========")
    print(f"[Parsed Answer] {pred_answer}")
    print(f"[Generator Tokens] {total_tokens}")
    print("\n[Raw Generator Output]")
    print(short_text(raw_generator_output))
    cprint("=" * 60, color="magenta")


def make_generator_debug_example(
    prediction: Dict[str, Any],
    label: str = "",
) -> Dict[str, Any]:
    raw_generator_output = str(prediction.get("raw_generator_output", "") or "")
    return {
        "debug_label": label,
        "dataset": prediction.get("dataset", ""),
        "problem_id": prediction.get("problem_id", ""),
        "problem_index": prediction.get("problem_index", ""),
        "is_correct": prediction.get("is_correct", ""),
        "score": prediction.get("score", ""),
        "pred_answer": prediction.get("pred_answer", ""),
        "extracted_pred": prediction.get("extracted_pred", ""),
        "gold_answer": prediction.get("gold_answer", ""),
        "raw_generator_output": raw_generator_output,
        "raw_generator_output_chars": len(raw_generator_output),
    }


# ============================================================
# OpenAI-compatible API wrappers
# ============================================================

def build_chat_url(base_url: str) -> str:
    base_url = str(base_url or "").rstrip("/")
    if base_url.endswith("/v1"):
        return base_url + "/chat/completions"
    return base_url + "/v1/chat/completions"


def resolve_api_key(api_key: Optional[str]) -> Optional[str]:
    if not api_key:
        return None

    api_key = str(api_key).strip()
    if not api_key:
        return None

    if api_key.startswith("env:"):
        env_name = api_key.replace("env:", "", 1)
        return os.environ.get(env_name, "")

    return api_key


def config_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off", ""}:
            return False
    return bool(value)


def should_send_chat_template_kwargs(base_url: str, cfg: Dict[str, Any]) -> bool:
    if "send_chat_template_kwargs" in cfg:
        return config_bool(cfg.get("send_chat_template_kwargs", False), default=False)

    base = str(base_url or "").lower()
    return "localhost" in base or "127.0.0.1" in base or "0.0.0.0" in base


def get_cfg_float(cfg: Dict[str, Any], keys: List[str], default: float) -> float:
    for key in keys:
        if key in cfg and cfg.get(key) is not None:
            return float(cfg.get(key))
    return float(default)


def get_cfg_optional_int(cfg: Dict[str, Any], keys: List[str]) -> Optional[int]:
    for key in keys:
        if key in cfg and cfg.get(key) is not None:
            value = cfg.get(key)
            if str(value).strip() == "":
                return None
            return int(value)
    return None


def get_cfg_optional_float(cfg: Dict[str, Any], keys: List[str]) -> Optional[float]:
    for key in keys:
        if key in cfg and cfg.get(key) is not None:
            value = cfg.get(key)
            if str(value).strip() == "":
                return None
            return float(value)
    return None


def call_chat_api(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    top_p: float = 0.95,
    top_k: Optional[int] = None,
    frequency_penalty: Optional[float] = None,
    presence_penalty: Optional[float] = None,
    repetition_penalty: Optional[float] = None,
    timeout: int = 300,
    api_key: Optional[str] = None,
    send_chat_template_kwargs: bool = False,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    url = build_chat_url(base_url)

    headers = {"Content-Type": "application/json"}

    api_key = resolve_api_key(api_key)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
    }

    if top_k is not None:
        payload["top_k"] = int(top_k)

    if frequency_penalty is not None:
        payload["frequency_penalty"] = float(frequency_penalty)

    if presence_penalty is not None:
        payload["presence_penalty"] = float(presence_penalty)

    if repetition_penalty is not None:
        payload["repetition_penalty"] = float(repetition_penalty)

    # For vLLM Qwen3 non-thinking mode.
    if send_chat_template_kwargs:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    if extra_body:
        payload.update(extra_body)

    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)

    try:
        resp.raise_for_status()
    except Exception as e:
        raise RuntimeError(
            f"API error: status={resp.status_code}, url={url}, model={model}, text={resp.text[:1200]}"
        ) from e

    data = resp.json()

    content = ""
    finish_reason = ""
    choices = data.get("choices", [])
    if choices:
        choice = choices[0] or {}
        message = choice.get("message", {}) or {}
        content = message.get("content", "") or ""
        finish_reason = str(choice.get("finish_reason", "") or "")

    usage = data.get("usage", {}) or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    total_tokens = int(
        usage.get("total_tokens", prompt_tokens + completion_tokens)
        or prompt_tokens + completion_tokens
    )

    return {
        "text": content,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "finish_reason": finish_reason,
        "max_tokens": int(max_tokens),
        "raw": data,
    }


def call_with_cfg(
    cfg: Dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    frequency_penalty: Optional[float] = None,
    presence_penalty: Optional[float] = None,
    repetition_penalty: Optional[float] = None,
    timeout: Optional[int] = None,
) -> Dict[str, Any]:
    base_url = str(cfg["base_url"])
    resolved_temperature = (
        get_cfg_float(cfg, ["temperature"], 0.0)
        if temperature is None else float(temperature)
    )
    resolved_top_p = (
        get_cfg_float(cfg, ["top_p", "topp", "topP"], 1.0)
        if top_p is None else float(top_p)
    )
    resolved_top_k = (
        get_cfg_optional_int(cfg, ["top_k", "topK", "topk"])
        if top_k is None else int(top_k)
    )
    resolved_frequency_penalty = (
        get_cfg_optional_float(cfg, ["frequency_penalty", "frequencyPenalty"])
        if frequency_penalty is None else float(frequency_penalty)
    )
    resolved_presence_penalty = (
        get_cfg_optional_float(cfg, ["presence_penalty", "presencePenalty"])
        if presence_penalty is None else float(presence_penalty)
    )
    resolved_repetition_penalty = (
        get_cfg_optional_float(cfg, ["repetition_penalty", "repetitionPenalty"])
        if repetition_penalty is None else float(repetition_penalty)
    )

    return call_chat_api(
        base_url=base_url,
        model=str(cfg["model"]),
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=resolved_temperature,
        max_tokens=int(cfg.get("max_tokens", 2048) if max_tokens is None else max_tokens),
        top_p=resolved_top_p,
        top_k=resolved_top_k,
        frequency_penalty=resolved_frequency_penalty,
        presence_penalty=resolved_presence_penalty,
        repetition_penalty=resolved_repetition_penalty,
        timeout=int(cfg.get("timeout", 300) if timeout is None else timeout),
        api_key=cfg.get("api_key", None),
        send_chat_template_kwargs=should_send_chat_template_kwargs(base_url, cfg),
        extra_body=cfg.get("extra_body", None),
    )


def call_with_api_retry(
    call_fn: Any,
    cfg: Dict[str, Any],
    component: str,
) -> Dict[str, Any]:
    """Retry transport/API failures without changing either prompt."""
    retry_rounds = max(
        0,
        int(cfg.get("api_retry_rounds", cfg.get("retry_rounds", 3)) or 0),
    )
    for retry_idx in range(retry_rounds + 1):
        try:
            return call_fn()
        except Exception as exc:
            if retry_idx >= retry_rounds:
                raise
            cprint(
                f"[WARNING] {component} API error; retrying "
                f"{retry_idx + 1}/{retry_rounds}: {repr(exc)}",
                color="red",
            )
    raise RuntimeError(f"{component} API retry loop exited unexpectedly")


def apply_reproducibility_overrides(
    planner_cfg: Dict[str, Any],
    worker_cfg: Dict[str, Any],
    generator_cfg: Dict[str, Any],
    deterministic: bool = False,
    seed: Optional[int] = None,
) -> None:
    """
    Optional runtime overrides for reproducible benchmark runs.
    Keeps config files usable for exploratory runs while allowing stable evals.
    """
    target_cfgs = [planner_cfg, worker_cfg, generator_cfg]

    if deterministic:
        for cfg in target_cfgs:
            cfg["temperature"] = 0.0
            cfg["top_p"] = 1.0

    if seed is not None:
        for cfg in target_cfgs:
            extra_body = dict(cfg.get("extra_body", {}) or {})
            extra_body["seed"] = int(seed)
            cfg["extra_body"] = extra_body


def generate_init_candidates_for_problem(
    problem: Dict[str, Any],
    benchmark: Any,
    planner_cfg: Dict[str, Any],
    graph_num: int,
    retry_rounds: int,
    max_width: int,
    ablation_mode: str = "none",
    expected_role_count: Optional[int] = None,
    invalid_diagnostics: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    task_text = get_task_text(problem, benchmark)
    init_prompt = append_ablation_prompt_constraint(
        build_init_prompt(task_text, max_width=max_width),
        ablation_mode=ablation_mode,
        stage="INIT",
    )

    candidates: List[Dict[str, Any]] = []

    for cand_idx in range(max(1, int(graph_num))):
        last_raw = ""
        last_meta: Dict[str, Any] = {
            "init_prompt": init_prompt,
            "raw_text": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "final_attempt_prompt_tokens": 0,
            "final_attempt_completion_tokens": 0,
            "final_attempt_total_tokens": 0,
            "retry_idx": 0,
            "invalid_attempts": 0,
            "retry_exhausted": False,
            "fallback": False,
            "valid_parse": False,
        }

        parsed = None

        retry_prompt_tokens = 0
        retry_completion_tokens = 0
        retry_total_tokens = 0
        init_invalid_attempts = 0

        for retry_idx in range(retry_rounds + 1):
            try:
                result = call_with_cfg(
                    cfg=planner_cfg,
                    system_prompt=PLANNER_SYSTEM_PROMPT,
                    user_prompt=init_prompt,
                    temperature=get_cfg_float(planner_cfg, ["temperature"], 0.7),
                    max_tokens=int(planner_cfg.get("max_tokens", 1200)),
                    top_p=get_cfg_float(planner_cfg, ["top_p", "topp", "topP"], 0.95),
                    top_k=get_cfg_optional_int(planner_cfg, ["top_k", "topK", "topk"]),
                    timeout=int(planner_cfg.get("timeout", 300)),
                )

                last_raw = str(result.get("text", "") or "")

                retry_prompt_tokens += int(result.get("prompt_tokens", 0) or 0)
                retry_completion_tokens += int(result.get("completion_tokens", 0) or 0)
                retry_total_tokens += int(result.get("total_tokens", 0) or 0)

                parsed = parse_init_planner_output(last_raw, max_width=max_width)
                if (
                    parsed is not None
                    and expected_role_count is not None
                    and len(parsed.get("agent_roles", []) or []) != int(expected_role_count)
                ):
                    cprint(
                        f"[WARNING] INIT role-count constraint failed. "
                        f"expected={expected_role_count}, "
                        f"got={len(parsed.get('agent_roles', []) or [])}; retrying.",
                        color="red",
                    )
                    parsed = None

                last_meta = {
                    "init_prompt": init_prompt,
                    "raw_text": last_raw,
                    "prompt_tokens": retry_prompt_tokens,
                    "completion_tokens": retry_completion_tokens,
                    "total_tokens": retry_total_tokens,
                    # Keep aggregate counters for call-level auditing, while
                    # exposing the only valid Planner action's own token cost.
                    "final_attempt_prompt_tokens": int(result.get("prompt_tokens", 0) or 0),
                    "final_attempt_completion_tokens": int(result.get("completion_tokens", 0) or 0),
                    "final_attempt_total_tokens": int(result.get("total_tokens", 0) or 0),
                    "retry_idx": retry_idx,
                    "invalid_attempts": init_invalid_attempts,
                    "fallback": False,
                    "valid_parse": parsed is not None,
                }

                if parsed is not None:
                    break

                cprint(
                    f"[WARNING] Invalid INIT output. cand={cand_idx + 1}/{graph_num}, retry={retry_idx}",
                    color="red",
                )
                diagnostic = diagnose_init_planner_failure(
                    text=last_raw,
                    max_width=max_width,
                    result=result,
                )
                diagnostic.update({
                    "candidate_index": cand_idx,
                    "retry_idx": retry_idx,
                })
                if (
                    diagnostic.get("reason") == "POSSIBLY_TRUNCATED_JSON"
                    or bool((diagnostic.get("generation", {}) or {}).get("possibly_truncated", False))
                ):
                    diagnostic["prompt_record"] = {
                        "kind": "planner_init",
                        "system_prompt": PLANNER_SYSTEM_PROMPT,
                        "user_prompt": init_prompt,
                        "output_tail": last_raw[-1200:],
                    }
                if invalid_diagnostics is not None:
                    invalid_diagnostics.append(diagnostic)
                init_invalid_attempts += 1
                last_meta["invalid_attempts"] = init_invalid_attempts
                print("[INIT INVALID DIAGNOSTIC]")
                print(json.dumps(diagnostic, ensure_ascii=False, indent=2))
                print("[RAW INIT OUTPUT BEGIN]")
                print(short_text(last_raw, 1200))
                print("[RAW INIT OUTPUT END]")

            except Exception as e:
                if invalid_diagnostics is not None:
                    invalid_diagnostics.append({
                        "reason": "API_ERROR",
                        "detail": repr(e),
                        "json_source": "none",
                        "json_structure": {},
                        "generation": {
                            "finish_reason": "api_error",
                            "completion_tokens": 0,
                            "max_tokens": int(planner_cfg.get("max_tokens", 1200)),
                            "completion_ratio": 0.0,
                            "possibly_truncated": False,
                        },
                        "candidate_index": cand_idx,
                        "retry_idx": retry_idx,
                    })
                init_invalid_attempts += 1
                last_meta["retry_idx"] = retry_idx
                last_meta["invalid_attempts"] = init_invalid_attempts
                cprint(
                    f"[WARNING] INIT API error. cand={cand_idx + 1}/{graph_num}, retry={retry_idx}, error={repr(e)}",
                    color="red",
                )

        if parsed is None:
            last_meta["retry_exhausted"] = True
            parsed = {
                "planning_reason": "Fallback used because Planner INIT output was invalid.",
                "planning_reasoning": "Fallback used because Planner INIT output was invalid.",
                "agent_roles": build_fallback_roles(
                    task_text=task_text,
                    count=int(expected_role_count or 1),
                ),
            }
            last_meta["fallback"] = True
            last_meta["valid_parse"] = False
            last_meta["raw_text"] = last_raw

        candidates.append({
            "candidate_index": cand_idx,
            "parsed": parsed,
            "text": planner_dict_to_text(parsed, include_sources=False),
            "token_meta": last_meta,
        })

    return candidates


def sample_adaptive_planner_candidates_with_retry(
    prompt: str,
    planner_cfg: Dict[str, Any],
    allowed_source_names: List[str],
    n: int,
    retry_rounds: int,
    max_width: int,
    required_action: Optional[str] = None,
    expected_expand_role_count: Optional[int] = None,
    ignore_source_routing: bool = False,
    invalid_diagnostics: Optional[List[Dict[str, Any]]] = None,
    retry_exhaustions: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Sample Adaptive Planner candidates.

    If any source_role_names / final_source_role_names does not match previous-layer role names,
    parse_adaptive_planner_output returns None and this function retries.
    """
    candidates: List[Dict[str, Any]] = []

    for cand_idx in range(max(1, int(n))):
        last_raw = ""

        retry_prompt_tokens = 0
        retry_completion_tokens = 0
        retry_total_tokens = 0

        for retry_idx in range(retry_rounds + 1):
            try:
                result = call_with_cfg(
                    cfg=planner_cfg,
                    system_prompt=PLANNER_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    temperature=get_cfg_float(planner_cfg, ["temperature"], 0.7),
                    max_tokens=int(planner_cfg.get("max_tokens", 1200)),
                    top_p=get_cfg_float(planner_cfg, ["top_p", "topp", "topP"], 0.95),
                    top_k=get_cfg_optional_int(planner_cfg, ["top_k", "topK", "topk"]),
                    timeout=int(planner_cfg.get("timeout", 300)),
                )

                last_raw = str(result.get("text", "") or "")

                retry_prompt_tokens += int(result.get("prompt_tokens", 0) or 0)
                retry_completion_tokens += int(result.get("completion_tokens", 0) or 0)
                retry_total_tokens += int(result.get("total_tokens", 0) or 0)

                parsed = parse_adaptive_planner_output(
                    text=last_raw,
                    allowed_source_names=allowed_source_names,
                    max_width=max_width,
                    ignore_source_routing=ignore_source_routing,
                )

                if parsed is not None and required_action is not None:
                    expected_action = str(required_action).strip().upper()
                    actual_action = str(parsed.get("action", "")).strip().upper()
                    if actual_action != expected_action:
                        cprint(
                            f"[WARNING] Adaptive action constraint failed. "
                            f"expected={expected_action}, got={actual_action}; retrying.",
                            color="red",
                        )
                        parsed = None

                if (
                    parsed is not None
                    and expected_expand_role_count is not None
                    and str(parsed.get("action", "")).strip().upper() == "EXPAND"
                    and len(parsed.get("agent_roles", []) or []) != int(expected_expand_role_count)
                ):
                    cprint(
                        f"[WARNING] Adaptive role-count constraint failed. "
                        f"expected={expected_expand_role_count}, "
                        f"got={len(parsed.get('agent_roles', []) or [])}; retrying.",
                        color="red",
                    )
                    parsed = None

                if parsed is not None:
                    candidates.append({
                        "candidate_index": cand_idx,
                        "text": last_raw,
                        "parsed": parsed,
                        # The unprefixed counters retain the previous aggregate
                        # semantics for ATO callers. Step-wise rollout consumes
                        # the final-attempt fields below for its training reward.
                        "prompt_tokens": retry_prompt_tokens,
                        "completion_tokens": retry_completion_tokens,
                        "total_tokens": retry_total_tokens,
                        "final_attempt_prompt_tokens": int(result.get("prompt_tokens", 0) or 0),
                        "final_attempt_completion_tokens": int(result.get("completion_tokens", 0) or 0),
                        "final_attempt_total_tokens": int(result.get("total_tokens", 0) or 0),
                        "retry_idx": retry_idx,
                    })
                    break

                cprint(
                    f"[WARNING] Invalid Adaptive Planner output. cand={cand_idx}, retry={retry_idx}",
                    color="red",
                )
                diagnostic = diagnose_adaptive_planner_failure(
                    text=last_raw,
                    allowed_source_names=allowed_source_names,
                    max_width=max_width,
                    result=result,
                )
                diagnostic.update({
                    "candidate_index": cand_idx,
                    "retry_idx": retry_idx,
                })
                if (
                    diagnostic.get("reason") == "POSSIBLY_TRUNCATED_JSON"
                    or bool((diagnostic.get("generation", {}) or {}).get("possibly_truncated", False))
                ):
                    diagnostic["prompt_record"] = {
                        "kind": "planner_adaptive",
                        "system_prompt": PLANNER_SYSTEM_PROMPT,
                        "user_prompt": prompt,
                        "available_source_names": allowed_source_names,
                        "output_tail": last_raw[-1200:],
                    }
                if invalid_diagnostics is not None:
                    invalid_diagnostics.append(diagnostic)
                print("[ADAPTIVE INVALID DIAGNOSTIC]")
                print(json.dumps(diagnostic, ensure_ascii=False, indent=2))
                print("[RAW ADAPTIVE OUTPUT BEGIN]")
                print(short_text(last_raw, 1200))
                print("[RAW ADAPTIVE OUTPUT END]")

            except Exception as e:
                if invalid_diagnostics is not None:
                    invalid_diagnostics.append({
                        "reason": "API_ERROR",
                        "detail": repr(e),
                        "json_source": "none",
                        "json_structure": {},
                        "generation": {
                            "finish_reason": "api_error",
                            "completion_tokens": 0,
                            "max_tokens": int(planner_cfg.get("max_tokens", 1200)),
                            "completion_ratio": 0.0,
                            "possibly_truncated": False,
                        },
                        "candidate_index": cand_idx,
                        "retry_idx": retry_idx,
                    })
                cprint(
                    f"[WARNING] Adaptive Planner API error. cand={cand_idx}, retry={retry_idx}, error={repr(e)}",
                    color="red",
                )

        else:
            cprint(
                f"[WARNING] Adaptive Planner candidate failed after retries. cand={cand_idx}",
                color="red",
            )
            if retry_exhaustions is not None:
                retry_exhaustions.append({
                    "stage": "ADAPTIVE_EXPAND",
                    "candidate_index": cand_idx,
                    "retry_rounds": int(retry_rounds),
                    "attempts": int(retry_rounds) + 1,
                    "prompt_tokens": int(retry_prompt_tokens),
                    "completion_tokens": int(retry_completion_tokens),
                    "total_tokens": int(retry_total_tokens),
                })

    return candidates


# ============================================================
# Rollout execution
# ============================================================

def build_next_inbox(
    role_cfgs: List[Dict[str, Any]],
    previous_layer_outputs: List[Dict[str, Any]],
    force_full_connectivity: bool = False,
) -> Dict[str, str]:
    prev_map = {
        item["role_name"]: item["output"]
        for item in previous_layer_outputs
    }

    inbox_map: Dict[str, str] = {}

    for role in role_cfgs:
        role_name = role["role_name"]
        source_role_names = (
            list(prev_map.keys())
            if force_full_connectivity
            else role.get("source_role_names", [])
        )

        chunks = []

        for src in source_role_names:
            if src not in prev_map:
                raise ValueError(
                    f"Invalid source role at execution time: {src!r}. "
                    f"Allowed: {list(prev_map.keys())}"
                )
            chunks.append(f"=== Handover from {src} ===\n{prev_map[src]}")

        inbox_map[role_name] = "\n\n--------------\n\n".join(chunks)

    return inbox_map


def execute_layer(
    task_text: str,
    role_cfgs: List[Dict[str, Any]],
    inbox_map: Dict[str, str],
    worker_cfg: Dict[str, Any],
    benchmark: Any = None,
    gold_answer: Any = None,
    include_role_name_in_system_prompt: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    if not role_cfgs:
        return [], {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    max_workers = int(worker_cfg.get("concurrency", worker_cfg.get("max_workers", 1)))
    max_workers = max(1, min(max_workers, len(role_cfgs)))
    python_tool_cfg = worker_cfg.get("python_tool", {})
    code_feedback_cfg = worker_cfg.get("code_feedback", {})
    worker_max_tokens = int(worker_cfg.get("max_tokens", 2048))
    truncation_near_limit_ratio = float(worker_cfg.get("truncation_near_limit_ratio", 0.95))
    truncation_retry_rounds = max(0, int(worker_cfg.get("truncation_retry_rounds", 0) or 0))

    def run_one_role(idx: int, role: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        role_name = role["role_name"]
        instruction_prompt = role["instruction_prompt"]
        role_system_prompt = (
            f"You are {role_name}.\n{instruction_prompt}"
            if include_role_name_in_system_prompt
            else instruction_prompt
        )
        worker_system_prompt, python_tool_enabled_for_role = prepare_worker_python_tool_prompt(
            role_system_prompt,
            python_tool_cfg,
            role_name=role_name,
        )
        inbox_text = inbox_map.get(role_name, "")

        user_prompt = build_worker_user_prompt(
            task_text,
            inbox_text,
        )

        def call_worker_once() -> Dict[str, Any]:
            return call_with_cfg(
                cfg=worker_cfg,
                system_prompt=worker_system_prompt,
                user_prompt=user_prompt,
                temperature=get_cfg_float(worker_cfg, ["temperature"], 0.2),
                max_tokens=worker_max_tokens,
                top_p=get_cfg_float(worker_cfg, ["top_p", "topp", "topP"], 0.95),
                top_k=get_cfg_optional_int(worker_cfg, ["top_k", "topK", "topk"]),
                timeout=int(worker_cfg.get("timeout", 300)),
            )

        result = call_with_api_retry(
            call_fn=call_worker_once,
            cfg=worker_cfg,
            component=f"WORKER role={role_name}",
        )
        truncation_meta = build_worker_truncation_meta(
            result=result,
            max_tokens=int(result.get("max_tokens", worker_max_tokens) or worker_max_tokens),
            near_limit_ratio=truncation_near_limit_ratio,
        )
        initial_truncation_meta = dict(truncation_meta)
        attempt_results = [result]
        retry_count = 0

        for retry_idx in range(truncation_retry_rounds):
            if not bool(truncation_meta.get("possibly_truncated", False)):
                break

            retry_count += 1
            cprint(
                f"[WORKER_TRUNCATION_RETRY] role={role_name} "
                f"retry={retry_count}/{truncation_retry_rounds} "
                f"finish_reason={truncation_meta.get('finish_reason', '')} "
                f"completion_tokens={truncation_meta.get('completion_tokens', 0)} "
                f"max_tokens={truncation_meta.get('max_tokens', worker_max_tokens)}",
                color="yellow",
            )
            result = call_with_api_retry(
                call_fn=call_worker_once,
                cfg=worker_cfg,
                component=f"WORKER role={role_name}",
            )
            attempt_results.append(result)
            truncation_meta = build_worker_truncation_meta(
                result=result,
                max_tokens=int(result.get("max_tokens", worker_max_tokens) or worker_max_tokens),
                near_limit_ratio=truncation_near_limit_ratio,
            )

        total_prompt_tokens = sum(int(x.get("prompt_tokens", 0) or 0) for x in attempt_results)
        total_completion_tokens = sum(int(x.get("completion_tokens", 0) or 0) for x in attempt_results)
        total_tokens = sum(int(x.get("total_tokens", 0) or 0) for x in attempt_results)
        retry_attempted = retry_count > 0
        retry_resolved = retry_attempted and not bool(truncation_meta.get("possibly_truncated", False))
        retry_still_truncated = retry_attempted and bool(truncation_meta.get("possibly_truncated", False))

        truncated_prompt_record = {}
        if bool(truncation_meta.get("possibly_truncated", False)):
            truncated_prompt_record = {
                "kind": "worker",
                "role_name": role_name,
                "system_prompt": worker_system_prompt,
                "user_prompt": user_prompt,
                "instruction_prompt": instruction_prompt,
                "inbox_chars": len(str(inbox_text or "")),
                "output_tail": str(result.get("text", "") or "")[-1200:],
                "generation": {
                    "finish_reason": str(result.get("finish_reason", "") or ""),
                    "completion_tokens": int(result.get("completion_tokens", 0) or 0),
                    "max_tokens": int(result.get("max_tokens", worker_max_tokens) or worker_max_tokens),
                    "completion_ratio": float(truncation_meta.get("completion_ratio", 0.0) or 0.0),
                    "possibly_truncated": bool(truncation_meta.get("possibly_truncated", False)),
                },
                "retry": {
                    "configured_rounds": truncation_retry_rounds,
                    "retry_count": retry_count,
                    "initial_generation": {
                        "finish_reason": str(initial_truncation_meta.get("finish_reason", "") or ""),
                        "completion_tokens": int(initial_truncation_meta.get("completion_tokens", 0) or 0),
                        "max_tokens": int(initial_truncation_meta.get("max_tokens", worker_max_tokens) or worker_max_tokens),
                        "completion_ratio": float(initial_truncation_meta.get("completion_ratio", 0.0) or 0.0),
                        "possibly_truncated": bool(initial_truncation_meta.get("possibly_truncated", False)),
                    },
                },
            }

        return idx, {
            "role_name": role_name,
            "output": result["text"].strip(),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
            "final_attempt_prompt_tokens": int(result["prompt_tokens"]),
            "final_attempt_completion_tokens": int(result["completion_tokens"]),
            "final_attempt_total_tokens": int(result["total_tokens"]),
            "worker_api_calls": len(attempt_results),
            "worker_initial_possibly_truncated": bool(
                initial_truncation_meta.get("possibly_truncated", False)
            ),
            "worker_truncation_retry_count": retry_count,
            "worker_truncation_retry_resolved": bool(retry_resolved),
            "worker_truncation_retry_still_truncated": bool(retry_still_truncated),
            "finish_reason": str(result.get("finish_reason", "") or ""),
            "max_tokens": int(result.get("max_tokens", worker_max_tokens) or worker_max_tokens),
            "possibly_truncated": bool(truncation_meta.get("possibly_truncated", False)),
            "truncation_meta": truncation_meta,
            "initial_truncation_meta": initial_truncation_meta,
            "truncated_prompt_record": truncated_prompt_record,
            "_python_tool_enabled_for_role": python_tool_enabled_for_role,
        }

    ordered_outputs: List[Optional[Dict[str, Any]]] = [None] * len(role_cfgs)

    if max_workers <= 1:
        for idx, role in enumerate(role_cfgs):
            out_idx, item = run_one_role(idx, role)
            ordered_outputs[out_idx] = item
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(run_one_role, idx, role)
                for idx, role in enumerate(role_cfgs)
            ]
            for future in as_completed(futures):
                out_idx, item = future.result()
                ordered_outputs[out_idx] = item

    outputs = [x for x in ordered_outputs if x is not None]
    python_tool_allowed_role_names = [
        str(x.get("role_name", "") or "")
        for x in outputs
        if bool(x.pop("_python_tool_enabled_for_role", False))
    ]
    outputs = postprocess_layer_tool_outputs(
        outputs,
        python_tool_cfg,
        allowed_role_names=python_tool_allowed_role_names,
    )
    outputs = postprocess_worker_code_feedback(
        layer_outputs=outputs,
        benchmark=benchmark,
        gold_answer=gold_answer,
        task_text=task_text,
        feedback_cfg=code_feedback_cfg,
    )

    token_stats = {
        "prompt_tokens": sum(int(x.get("prompt_tokens", 0) or 0) for x in outputs),
        "completion_tokens": sum(int(x.get("completion_tokens", 0) or 0) for x in outputs),
        "total_tokens": sum(int(x.get("total_tokens", 0) or 0) for x in outputs),
        "worker_prompt_tokens": sum(int(x.get("prompt_tokens", 0) or 0) for x in outputs),
        "worker_completion_tokens": sum(int(x.get("completion_tokens", 0) or 0) for x in outputs),
        "worker_total_tokens": sum(int(x.get("total_tokens", 0) or 0) for x in outputs),
    }
    token_stats.update(collect_worker_truncation_stats(outputs))

    return outputs, token_stats


def select_final_layer_outputs(
    current_layer_outputs: List[Dict[str, Any]],
    final_source_role_names: Optional[List[str]] = None,
    force_all_outputs: bool = False,
) -> List[Dict[str, Any]]:
    if force_all_outputs:
        return current_layer_outputs

    final_source_role_names = final_source_role_names or []

    if not final_source_role_names:
        return current_layer_outputs

    selected_set = set(
        str(x).strip()
        for x in final_source_role_names
        if str(x).strip()
    )

    selected = [
        item for item in current_layer_outputs
        if str(item.get("role_name", "")).strip() in selected_set
    ]

    return selected if selected else current_layer_outputs


def generator_answer(
    task_text: str,
    final_layer_outputs: List[Dict[str, Any]],
    generator_cfg: Dict[str, Any],
    benchmark: Any,
    gold_answer: Any = None,
) -> Tuple[Any, str, Dict[str, int], str]:
    if hasattr(benchmark, "build_generator_prompt"):
        prompt = benchmark.build_generator_prompt(task_text, final_layer_outputs)
    else:
        prompt = build_generator_prompt(task_text, final_layer_outputs)

    system_prompt = "You are a careful final answer generator."
    if str(getattr(benchmark, "GENERATOR_PROMPT_MODE", "")).strip().lower() == "moa":
        system_prompt = build_moa_aggregation_system_prompt()

    def call_generator_with_cfg(**kwargs: Any) -> Dict[str, Any]:
        """Keep generator repair calls on the same configured API path."""
        return call_with_api_retry(
            call_fn=lambda: call_with_cfg(
                cfg=generator_cfg,
                system_prompt=str(kwargs.get("system_prompt", "")),
                user_prompt=str(kwargs.get("user_prompt", "")),
                temperature=kwargs.get("temperature", None),
                max_tokens=kwargs.get("max_tokens", None),
                top_p=kwargs.get("top_p", None),
                timeout=kwargs.get("timeout", None),
            ),
            cfg=generator_cfg,
            component="GENERATOR repair",
        )

    generator_max_tokens = int(generator_cfg.get("max_tokens", 1024))
    generator_near_limit_ratio = float(
        generator_cfg.get(
            "truncation_near_limit_ratio",
            generator_cfg.get("generator_truncation_near_limit_ratio", 0.95),
        )
    )
    generator_retry_rounds = max(
        0,
        int(
            generator_cfg.get(
                "truncation_retry_rounds",
                generator_cfg.get("generator_truncation_retry_rounds", 1),
            )
            or 0
        ),
    )

    def call_generator_once() -> Dict[str, Any]:
        return call_with_api_retry(
            call_fn=lambda: call_with_cfg(
                cfg=generator_cfg,
                system_prompt=system_prompt,
                user_prompt=prompt,
                temperature=get_cfg_float(generator_cfg, ["temperature"], 0.0),
                max_tokens=generator_max_tokens,
                top_p=get_cfg_float(generator_cfg, ["top_p", "topp", "topP"], 1.0),
                top_k=get_cfg_optional_int(generator_cfg, ["top_k", "topK", "topk"]),
                timeout=int(generator_cfg.get("timeout", 180)),
            ),
            cfg=generator_cfg,
            component="GENERATOR",
        )

    result = call_generator_once()
    attempt_results = [result]
    truncation_meta = build_worker_truncation_meta(
        result=result,
        max_tokens=int(result.get("max_tokens", generator_max_tokens) or generator_max_tokens),
        near_limit_ratio=generator_near_limit_ratio,
    )
    initial_truncation_meta = dict(truncation_meta)
    retry_count = 0

    for retry_idx in range(generator_retry_rounds):
        if not bool(truncation_meta.get("possibly_truncated", False)):
            break

        retry_count += 1
        cprint(
            f"[GENERATOR_TRUNCATION_RETRY] retry={retry_count}/{generator_retry_rounds} "
            f"finish_reason={truncation_meta.get('finish_reason', '')} "
            f"completion_tokens={truncation_meta.get('completion_tokens', 0)} "
            f"max_tokens={truncation_meta.get('max_tokens', generator_max_tokens)}",
            color="yellow",
        )
        result = call_generator_once()
        attempt_results.append(result)
        truncation_meta = build_worker_truncation_meta(
            result=result,
            max_tokens=int(result.get("max_tokens", generator_max_tokens) or generator_max_tokens),
            near_limit_ratio=generator_near_limit_ratio,
        )

    raw_text = result["text"].strip()

    extra_tokens = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }

    if hasattr(benchmark, "postprocess_generation"):
        pred, raw_text, extra_tokens = benchmark.postprocess_generation(
            raw_output=raw_text,
            task_text=task_text,
            final_layer_outputs=final_layer_outputs,
            gold_answer=gold_answer,
            call_llm_fn=call_generator_with_cfg,
            generator_cfg=generator_cfg,
        )
    else:
        if hasattr(benchmark, "parse_prediction"):
            pred = benchmark.parse_prediction(raw_text)
        else:
            pred = raw_text

        if str(pred).strip().upper() == "INVALID" and hasattr(benchmark, "repair_prediction"):
            pred = benchmark.repair_prediction(
                raw_output=raw_text,
                task_text=task_text,
            )

    if str(pred).strip().upper() == "INVALID" and hasattr(benchmark, "repair_prediction"):
        pred = benchmark.repair_prediction(
            raw_output=raw_text,
            task_text=task_text,
        )

    token_stats = {
        "prompt_tokens": sum(int(x.get("prompt_tokens", 0) or 0) for x in attempt_results)
        + int(extra_tokens.get("prompt_tokens", 0) or 0),
        "completion_tokens": sum(int(x.get("completion_tokens", 0) or 0) for x in attempt_results)
        + int(extra_tokens.get("completion_tokens", 0) or 0),
        "total_tokens": sum(int(x.get("total_tokens", 0) or 0) for x in attempt_results)
        + int(extra_tokens.get("total_tokens", 0) or 0),
        "generator_prompt_tokens": sum(int(x.get("prompt_tokens", 0) or 0) for x in attempt_results)
        + int(extra_tokens.get("prompt_tokens", 0) or 0),
        "generator_completion_tokens": sum(int(x.get("completion_tokens", 0) or 0) for x in attempt_results)
        + int(extra_tokens.get("completion_tokens", 0) or 0),
        "generator_total_tokens": sum(int(x.get("total_tokens", 0) or 0) for x in attempt_results)
        + int(extra_tokens.get("total_tokens", 0) or 0),
        "generator_api_calls": len(attempt_results)
        + int(extra_tokens.get("generator_api_calls", 0) or 0),
        "generator_initial_possibly_truncated": int(
            bool(initial_truncation_meta.get("possibly_truncated", False))
        ),
        "generator_truncation_retry_count": retry_count,
        "generator_truncation_retry_resolved": int(
            retry_count > 0 and not bool(truncation_meta.get("possibly_truncated", False))
        ),
        "generator_truncation_retry_still_truncated": int(
            retry_count > 0 and bool(truncation_meta.get("possibly_truncated", False))
        ),
        "generator_max_completion_ratio": float(
            max(
                build_worker_truncation_meta(
                    result=x,
                    max_tokens=int(x.get("max_tokens", generator_max_tokens) or generator_max_tokens),
                    near_limit_ratio=generator_near_limit_ratio,
                ).get("completion_ratio", 0.0)
                for x in attempt_results
            )
        ),
    }

    return pred, raw_text, token_stats, prompt


def count_role_redundancy(role_cfgs: List[Dict[str, Any]]) -> int:
    names = [str(r.get("role_name", "")).strip().lower() for r in role_cfgs]
    names = [x for x in names if x]
    return max(0, len(names) - len(set(names)))


# ============================================================
# Evaluation / reward
# ============================================================

def benchmark_identity(benchmark: Any) -> str:
    name_parts = [
        str(getattr(benchmark, "name", "") or ""),
        benchmark.__class__.__name__,
    ]
    return " ".join(name_parts).lower()


def should_use_continuous_score(benchmark: Any) -> bool:
    ident = benchmark_identity(benchmark)
    continuous_keywords = [
        "hotpot",
        "hotpotqa",
        "drop",
        "squad",
        "naturalquestions",
        "nq",
        "triviaqa",
    ]
    return any(k in ident for k in continuous_keywords)


def evaluate_prediction(
    pred_answer: Any,
    gold_answer: Any,
    benchmark: Any,
) -> Tuple[float, int, str]:
    extracted_pred = pred_answer

    if should_use_continuous_score(benchmark) and hasattr(benchmark, "calculate_score"):
        try:
            score, extracted_pred = benchmark.calculate_score(gold_answer, pred_answer)
            score = float(score)
        except Exception:
            score = 0.0
            extracted_pred = pred_answer

        if hasattr(benchmark, "is_correct"):
            try:
                is_correct = 1 if benchmark.is_correct(extracted_pred, gold_answer) else 0
            except Exception:
                is_correct = 1 if score >= 1.0 else 0
        else:
            is_correct = 1 if score >= 1.0 else 0

        return score, is_correct, str(extracted_pred)

    if hasattr(benchmark, "is_correct"):
        try:
            is_correct = 1 if benchmark.is_correct(pred_answer, gold_answer) else 0
        except Exception:
            is_correct = 0
    else:
        is_correct = 1 if str(pred_answer).strip() == str(gold_answer).strip() else 0

    score = float(is_correct)

    if hasattr(benchmark, "parse_prediction"):
        try:
            extracted_pred = benchmark.parse_prediction(str(pred_answer))
        except Exception:
            extracted_pred = pred_answer

    return score, is_correct, str(extracted_pred)


def compute_reward(
    pred_answer: Any,
    gold_answer: Any,
    total_tokens: int,
    max_depth_reached: int,
    total_role_redundancy: int,
    reward_cfg: Dict[str, Any],
    benchmark: Any,
) -> Tuple[float, Dict[str, Any]]:
    task_score, is_correct, extracted_pred = evaluate_prediction(
        pred_answer=pred_answer,
        gold_answer=gold_answer,
        benchmark=benchmark,
    )

    token_penalty = float(reward_cfg.get("token_penalty", 0.0))
    depth_penalty = float(reward_cfg.get("depth_penalty", 0.0))
    redundancy_penalty = float(reward_cfg.get("redundancy_penalty", 0.0))

    reward = (
        float(task_score)
        - token_penalty * float(total_tokens)
        - depth_penalty * float(max_depth_reached)
        - redundancy_penalty * float(total_role_redundancy)
    )

    reward_breakdown = {
        "task_score": float(task_score),
        "score": float(task_score),
        "is_correct": int(is_correct),
        "correctness": float(task_score),
        "extracted_pred": str(extracted_pred),
        "token_cost_term": token_penalty * float(total_tokens),
        "depth_cost_term": depth_penalty * float(max_depth_reached),
        "redundancy_cost_term": redundancy_penalty * float(total_role_redundancy),
        "reward": float(reward),
    }

    return float(reward), reward_breakdown


def aggregate_child_rewards(rewards: List[float], mode: str) -> float:
    if not rewards:
        return 0.0
    if mode == "max":
        return max(rewards)
    return float(statistics.mean(rewards))


# ============================================================
# Recursive rollout
# ============================================================

def rollout_from_state(
    task_text: str,
    gold_answer: Any,
    current_layer_outputs: List[Dict[str, Any]],
    layer_index: int,
    max_depth: int,
    planner_cfg: Dict[str, Any],
    worker_cfg: Dict[str, Any],
    generator_cfg: Dict[str, Any],
    reward_cfg: Dict[str, Any],
    benchmark: Any,
    planner_records: List[Dict[str, Any]],
    accumulated_token_stats: Dict[str, Any],
    accumulated_redundancy: int,
    subtree_agg: str = "mean",
    is_inference: bool = False,
    adaptive_invalid_diagnostics: Optional[List[Dict[str, Any]]] = None,
    retry_exhaustions: Optional[List[Dict[str, Any]]] = None,
    force_full_connectivity: bool = False,
    force_expand_until_max_depth: bool = False,
    expected_expand_role_count: Optional[int] = None,
    use_shared_worker_prompt: bool = False,
    capture_worker_trace: bool = False,
    worker_trace: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    trace_fields = (
        {"worker_trace": list(worker_trace or [])}
        if capture_worker_trace
        else {}
    )

    if layer_index >= max_depth:
        pred_answer, raw_generator_output, gen_tokens, generator_prompt = generator_answer(
            task_text=task_text,
            final_layer_outputs=current_layer_outputs,
            generator_cfg=generator_cfg,
            benchmark=benchmark,
            gold_answer=gold_answer,
        )

        final_token_stats = merge_token_stats(accumulated_token_stats, gen_tokens)
        total_tokens = final_token_stats["total_tokens"]

        reward, reward_breakdown = compute_reward(
            pred_answer=pred_answer,
            gold_answer=gold_answer,
            total_tokens=total_tokens,
            max_depth_reached=layer_index,
            total_role_redundancy=accumulated_redundancy,
            reward_cfg=reward_cfg,
            benchmark=benchmark,
        )

        return {
            "reward": reward,
            "reward_breakdown": reward_breakdown,
            "pred_answer": pred_answer,
            "raw_generator_output": raw_generator_output,
            "leaf_depth": layer_index,
            "prompt_tokens": final_token_stats["prompt_tokens"],
            "completion_tokens": final_token_stats["completion_tokens"],
            "total_tokens": total_tokens,
            **component_token_fields(final_token_stats),
            **worker_truncation_fields(final_token_stats),
            "controller_decision": "FORCE_FINALIZE_MAX_DEPTH",
            "adaptive_action": "FORCE_FINALIZE_MAX_DEPTH",
            "generator_prompt": generator_prompt,
            "final_layer_outputs": current_layer_outputs,
            **trace_fields,
        }

    prev_role_names = [str(x["role_name"]) for x in current_layer_outputs]

    forced_expand = bool(force_expand_until_max_depth and layer_index < max_depth)
    adaptive_prompt = append_ablation_prompt_constraint(
        build_expand_prompt(
            task_text=task_text,
            previous_layer_outputs=current_layer_outputs,
            layer_index=layer_index + 1,
            max_width=int(planner_cfg.get("max_width", 5)),
        ),
        ablation_mode=(
            "full_connectivity" if force_full_connectivity
            else "fixed_width_3" if expected_expand_role_count == 3
            else "none"
        ),
        stage="ADAPTIVE_EXPAND",
        force_expand=forced_expand,
    )

    state_signature = stable_hash(adaptive_prompt)

    if is_inference:
        n_expand = int(planner_cfg.get("expand_num_inference", 1))
    else:
        n_expand = int(planner_cfg.get("expand_num", 2))

    retry_exhaustions_before = len(retry_exhaustions or [])
    planner_candidates = sample_adaptive_planner_candidates_with_retry(
        prompt=adaptive_prompt,
        planner_cfg=planner_cfg,
        allowed_source_names=prev_role_names,
        n=n_expand,
        retry_rounds=int(planner_cfg.get("retry_rounds", 5)),
        max_width=int(planner_cfg.get("max_width", 5)),
        required_action="EXPAND" if forced_expand else None,
        expected_expand_role_count=expected_expand_role_count,
        ignore_source_routing=force_full_connectivity,
        invalid_diagnostics=adaptive_invalid_diagnostics,
        retry_exhaustions=retry_exhaustions,
    )

    if not planner_candidates and forced_expand:
        failed_attempts = (retry_exhaustions or [])[retry_exhaustions_before:]
        failed_tokens = {
            token_type: sum(int(item.get(token_type, 0) or 0) for item in failed_attempts)
            for token_type in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        fallback_role_name = f"FixedDepthFallbackLayer{layer_index + 1}"
        planner_candidates = [{
            "candidate_index": -1,
            "text": "",
            "parsed": {
                "planning_reason": (
                    "Fixed-depth fallback used because the planner did not produce a valid "
                    "EXPAND action after retries."
                ),
                "action": "EXPAND",
                "final_source_role_names": [],
                "agent_roles": [{
                    "role_name": fallback_role_name,
                    "source_role_names": list(prev_role_names),
                    "instruction_prompt": (
                        "Synthesize, verify, and extend all preceding expert outputs before "
                        "passing a rigorous solution to the next fixed-depth layer."
                    ),
                }],
            },
            **failed_tokens,
            "retry_idx": int(planner_cfg.get("retry_rounds", 5)) + 1,
            "fixed_depth_fallback": True,
        }]
        cprint(
            "[WARNING] Fixed-depth planner retries exhausted; using a one-role "
            "all-source expansion fallback to preserve depth=3.",
            color="yellow",
        )

    if not planner_candidates:
        cprint(
            "[WARNING] No valid Adaptive Planner candidates after retries. "
            "Force final generation with current layer outputs.",
            color="red",
        )

        pred_answer, raw_generator_output, gen_tokens, generator_prompt = generator_answer(
            task_text=task_text,
            final_layer_outputs=current_layer_outputs,
            generator_cfg=generator_cfg,
            benchmark=benchmark,
            gold_answer=gold_answer,
        )

        failed_planner_tokens = {
            "prompt_tokens": sum(
                int(item.get("prompt_tokens", 0) or 0)
                for item in (retry_exhaustions or [])
            ),
            "completion_tokens": sum(
                int(item.get("completion_tokens", 0) or 0)
                for item in (retry_exhaustions or [])
            ),
            "total_tokens": sum(
                int(item.get("total_tokens", 0) or 0)
                for item in (retry_exhaustions or [])
            ),
        }
        failed_planner_tokens.update({
            "planner_prompt_tokens": failed_planner_tokens["prompt_tokens"],
            "planner_completion_tokens": failed_planner_tokens["completion_tokens"],
            "planner_total_tokens": failed_planner_tokens["total_tokens"],
        })
        final_token_stats = merge_token_stats(
            accumulated_token_stats,
            failed_planner_tokens,
            gen_tokens,
        )
        total_tokens = final_token_stats["total_tokens"]

        reward, reward_breakdown = compute_reward(
            pred_answer=pred_answer,
            gold_answer=gold_answer,
            total_tokens=total_tokens,
            max_depth_reached=layer_index,
            total_role_redundancy=accumulated_redundancy,
            reward_cfg=reward_cfg,
            benchmark=benchmark,
        )

        return {
            "reward": reward,
            "reward_breakdown": reward_breakdown,
            "pred_answer": pred_answer,
            "raw_generator_output": raw_generator_output,
            "leaf_depth": layer_index,
            "prompt_tokens": final_token_stats["prompt_tokens"],
            "completion_tokens": final_token_stats["completion_tokens"],
            "total_tokens": total_tokens,
            **component_token_fields(final_token_stats),
            **worker_truncation_fields(final_token_stats),
            "controller_decision": "ADAPTIVE_PARSE_FAILED_FORCE_FINALIZE",
            "adaptive_action": "ADAPTIVE_PARSE_FAILED_FORCE_FINALIZE",
            "adaptive_prompt": adaptive_prompt,
            "generator_prompt": generator_prompt,
            "final_layer_outputs": current_layer_outputs,
            **trace_fields,
        }

    child_results: List[Dict[str, Any]] = []
    candidate_rewards: List[float] = []

    for cand in planner_candidates:
        cand_idx = int(cand.get("candidate_index", 0))
        cand_text = cand["text"]
        parsed = cand["parsed"]

        action = str(parsed.get("action", "EXPAND")).strip().upper()
        # Record exactly what the Planner returned before the execution-only
        # instruction override below.
        planner_output_text = adaptive_planner_dict_to_text(parsed)
        if use_shared_worker_prompt and action == "EXPAND":
            parsed = dict(parsed)
            parsed["agent_roles"] = normalize_shared_prompt_roles(
                role_cfgs=parsed.get("agent_roles", []) or [],
            )
        parsed_roles = parsed.get("agent_roles", []) or []
        generated_role_count = len(parsed_roles) if action == "EXPAND" else 0

        planner_record = {
            "stage": "ADAPTIVE_EXPAND",
            "action": action,
            "layer_index": layer_index + 1,
            "role_count": generated_role_count,
            "role_names": [
                str(role.get("role_name", "") or "")
                for role in parsed_roles
                if isinstance(role, dict)
            ],
            "worker_instruction_prompt_overridden": use_shared_worker_prompt,
            "state_signature": state_signature,
            "prompt": adaptive_prompt,
            "planner_output": planner_output_text,
            "raw_planner_output": cand_text,
            "prompt_tokens": int(cand.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(cand.get("completion_tokens", 0) or 0),
            "total_tokens": int(cand.get("total_tokens", 0) or 0),
            "reward": None,
            "reward_breakdown": None,
            "candidate_index": cand_idx,
            "retry_idx": int(cand.get("retry_idx", 0) or 0),
            "routing_applied": (
                "FULL_CONNECTIVITY" if force_full_connectivity else "PLANNER_SPARSE_ROUTING"
            ),
            "fixed_depth_fallback": bool(cand.get("fixed_depth_fallback", False)),
        }

        token_stats_after_planner = merge_token_stats(
            accumulated_token_stats,
            {
                "prompt_tokens": int(cand.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(cand.get("completion_tokens", 0) or 0),
                "total_tokens": int(cand.get("total_tokens", 0) or 0),
                "planner_prompt_tokens": int(cand.get("prompt_tokens", 0) or 0),
                "planner_completion_tokens": int(cand.get("completion_tokens", 0) or 0),
                "planner_total_tokens": int(cand.get("total_tokens", 0) or 0),
            },
        )

        cprint(
            f"\n[Adaptive Planner] layer={layer_index} cand={cand_idx} action={action} "
            f"| tokens={cand.get('total_tokens', 0)} | retry={cand.get('retry_idx', 0)}",
            color="blue",
        )

        print_planner_roles("ADAPTIVE_EXPAND", layer_index + 1, parsed)

        if action == "FINALIZE":
            final_outputs = select_final_layer_outputs(
                current_layer_outputs=current_layer_outputs,
                final_source_role_names=parsed.get("final_source_role_names", []),
                force_all_outputs=force_full_connectivity,
            )

            pred_answer, raw_generator_output, gen_tokens, generator_prompt = generator_answer(
                task_text=task_text,
                final_layer_outputs=final_outputs,
                generator_cfg=generator_cfg,
                benchmark=benchmark,
                gold_answer=gold_answer,
            )

            print_final_answer(
                pred_answer=pred_answer,
                raw_generator_output=raw_generator_output,
                total_tokens=int(gen_tokens.get("total_tokens", 0) or 0),
            )

            final_token_stats = merge_token_stats(token_stats_after_planner, gen_tokens)
            total_tokens = final_token_stats["total_tokens"]

            reward, reward_breakdown = compute_reward(
                pred_answer=pred_answer,
                gold_answer=gold_answer,
                total_tokens=total_tokens,
                max_depth_reached=layer_index,
                total_role_redundancy=accumulated_redundancy,
                reward_cfg=reward_cfg,
                benchmark=benchmark,
            )

            result = {
                "reward": reward,
                "reward_breakdown": reward_breakdown,
                "pred_answer": pred_answer,
                "raw_generator_output": raw_generator_output,
                "leaf_depth": layer_index,
                "prompt_tokens": final_token_stats["prompt_tokens"],
                "completion_tokens": final_token_stats["completion_tokens"],
                "total_tokens": total_tokens,
                **component_token_fields(final_token_stats),
                **worker_truncation_fields(final_token_stats),
                "controller_decision": "FINALIZE",
                "adaptive_action": "FINALIZE",
                "adaptive_prompt": adaptive_prompt,
                "generator_prompt": generator_prompt,
                "final_layer_outputs": final_outputs,
                "final_source_role_names": parsed.get("final_source_role_names", []),
                **trace_fields,
            }

            planner_record["reward"] = reward
            planner_record["reward_breakdown"] = reward_breakdown
            planner_records.append(planner_record)

            child_results.append(result)
            candidate_rewards.append(reward)
            continue

        role_cfgs = parsed_roles

        if not role_cfgs:
            planner_record["reward"] = -1e9
            planner_record["reward_breakdown"] = {
                "reward": -1e9,
                "reason": "EXPAND action produced no roles.",
            }
            planner_records.append(planner_record)

            child_result = {
                "reward": -1e9,
                "reward_breakdown": {},
                "pred_answer": "INVALID",
                "raw_generator_output": "",
                "leaf_depth": layer_index,
                "prompt_tokens": token_stats_after_planner["prompt_tokens"],
                "completion_tokens": token_stats_after_planner["completion_tokens"],
                "total_tokens": token_stats_after_planner["total_tokens"],
                **component_token_fields(token_stats_after_planner),
                **worker_truncation_fields(token_stats_after_planner),
                "controller_decision": "EXPAND_NO_ROLES",
                "adaptive_action": "EXPAND",
                "adaptive_prompt": adaptive_prompt,
                "final_layer_outputs": current_layer_outputs,
                **trace_fields,
            }

            child_results.append(child_result)
            candidate_rewards.append(child_result["reward"])
            continue

        redundancy_here = count_role_redundancy(role_cfgs)

        inbox_map = build_next_inbox(
            role_cfgs=role_cfgs,
            previous_layer_outputs=current_layer_outputs,
            force_full_connectivity=force_full_connectivity,
        )

        next_layer_outputs, worker_tokens = execute_layer(
            task_text=task_text,
            role_cfgs=role_cfgs,
            inbox_map=inbox_map,
            worker_cfg=worker_cfg,
            benchmark=benchmark,
            gold_answer=gold_answer,
            include_role_name_in_system_prompt=not use_shared_worker_prompt,
        )

        print_layer_outputs(layer_index + 1, next_layer_outputs)

        child_token_stats = merge_token_stats(
            token_stats_after_planner,
            worker_tokens,
        )

        child_result = rollout_from_state(
            task_text=task_text,
            gold_answer=gold_answer,
            current_layer_outputs=next_layer_outputs,
            layer_index=layer_index + 1,
            max_depth=max_depth,
            planner_cfg=planner_cfg,
            worker_cfg=worker_cfg,
            generator_cfg=generator_cfg,
            reward_cfg=reward_cfg,
            benchmark=benchmark,
            planner_records=planner_records,
            accumulated_token_stats=child_token_stats,
            accumulated_redundancy=accumulated_redundancy + redundancy_here,
            subtree_agg=subtree_agg,
            is_inference=is_inference,
            adaptive_invalid_diagnostics=adaptive_invalid_diagnostics,
            retry_exhaustions=retry_exhaustions,
            force_full_connectivity=force_full_connectivity,
            force_expand_until_max_depth=force_expand_until_max_depth,
            expected_expand_role_count=expected_expand_role_count,
            use_shared_worker_prompt=use_shared_worker_prompt,
            capture_worker_trace=capture_worker_trace,
            worker_trace=(
                list(worker_trace or [])
                + [make_worker_trace_layer(layer_index + 1, next_layer_outputs)]
                if capture_worker_trace
                else None
            ),
        )

        planner_record["reward"] = child_result["reward"]
        planner_record["reward_breakdown"] = child_result.get("reward_breakdown", {})
        planner_records.append(planner_record)

        child_results.append(child_result)
        candidate_rewards.append(child_result["reward"])

    subtree_reward = aggregate_child_rewards(candidate_rewards, subtree_agg)
    best_child = max(child_results, key=lambda x: x["reward"]) if child_results else None

    if best_child is None:
        return {
            "reward": -1e9,
            "reward_breakdown": {},
            "pred_answer": "INVALID",
            "raw_generator_output": "",
            "leaf_depth": layer_index,
            "prompt_tokens": accumulated_token_stats["prompt_tokens"],
            "completion_tokens": accumulated_token_stats["completion_tokens"],
            "total_tokens": accumulated_token_stats["total_tokens"],
            **component_token_fields(accumulated_token_stats),
            **worker_truncation_fields(accumulated_token_stats),
            "controller_decision": "ADAPTIVE_PLANNER_FAILED",
            "adaptive_action": "FAILED",
            "adaptive_prompt": adaptive_prompt,
            "final_layer_outputs": current_layer_outputs,
            **trace_fields,
        }

    result = dict(best_child)
    result["reward"] = subtree_reward
    result["adaptive_prompt"] = adaptive_prompt
    result["adaptive_child_rewards"] = candidate_rewards

    return result


# ============================================================
# Planner-free static 3x3 workflow
# ============================================================

def run_planner_free_static_3x3_problem(
    dataset_name: str,
    problem_idx: int,
    problem: Dict[str, Any],
    num_problems: int,
    benchmark: Any,
    worker_cfg: Dict[str, Any],
    generator_cfg: Dict[str, Any],
    reward_cfg: Dict[str, Any],
    quiet: bool = False,
    save_worker_trace: bool = False,
) -> Dict[str, Any]:
    """Execute the fixed three-layer, three-role, full-connectivity baseline.

    This deliberately has no Planner request, no Planner-generated role text,
    no routing decision, and no early stopping.  The role templates are fixed
    in ``SHARED_WORKER_PROMPT``; only task text and preceding worker
    outputs enter the normal worker prompts.
    """
    pid_raw = get_problem_id(problem, benchmark, problem_idx)
    pid = f"{dataset_name}:{pid_raw}"
    task_text = get_task_text(problem, benchmark)
    gold_answer = get_gold_answer(problem, benchmark)
    difficulty_value = parse_difficulty_value(
        problem.get("difficulty", None),
        problem.get("level", None),
    )
    level_text = str(problem.get("level", "") or "").strip()
    subject_text = str(
        problem.get("subject", problem.get("type", problem.get("topic", ""))) or ""
    ).strip()

    cprint(
        f"\n[Problem] dataset={dataset_name} index={problem_idx + 1}/{num_problems} "
        f"pid={pid} | planner-free static 3x3",
        color="cyan",
    )
    if not quiet:
        print(short_text(task_text, 1000))

    accumulated_token_stats = merge_token_stats()
    static_layers: List[Dict[str, Any]] = []
    current_layer_outputs: List[Dict[str, Any]] = []
    worker_trace: List[Dict[str, Any]] = []

    for layer_index in range(1, 4):
        previous_role_names = [
            str(item.get("role_name", "") or "")
            for item in current_layer_outputs
            if str(item.get("role_name", "") or "")
        ]
        role_cfgs = build_static_3x3_roles(
            layer_index=layer_index,
            previous_role_names=previous_role_names if layer_index > 1 else None,
        )
        inbox_map = (
            {role["role_name"]: "" for role in role_cfgs}
            if layer_index == 1
            else build_next_inbox(
                role_cfgs=role_cfgs,
                previous_layer_outputs=current_layer_outputs,
                force_full_connectivity=True,
            )
        )
        next_layer_outputs, worker_tokens = execute_layer(
            task_text=task_text,
            role_cfgs=role_cfgs,
            inbox_map=inbox_map,
            worker_cfg=worker_cfg,
            benchmark=benchmark,
            gold_answer=gold_answer,
            include_role_name_in_system_prompt=False,
        )
        accumulated_token_stats = merge_token_stats(accumulated_token_stats, worker_tokens)
        static_layers.append({
            "layer_index": layer_index,
            "role_names": [role["role_name"] for role in role_cfgs],
            "routing": "ROOT_INPUT" if layer_index == 1 else "FULL_CONNECTIVITY",
        })
        current_layer_outputs = next_layer_outputs
        if save_worker_trace:
            worker_trace.append(
                make_worker_trace_layer(layer_index, current_layer_outputs)
            )

        if not quiet:
            cprint(
                f"\n[Static 3x3] layer={layer_index} roles="
                f"{[role['role_name'] for role in role_cfgs]}",
                color="blue",
            )
            print_layer_outputs(layer_index, current_layer_outputs)

    pred_answer, raw_generator_output, generator_tokens, generator_prompt = generator_answer(
        task_text=task_text,
        final_layer_outputs=current_layer_outputs,
        generator_cfg=generator_cfg,
        benchmark=benchmark,
        gold_answer=gold_answer,
    )
    final_token_stats = merge_token_stats(accumulated_token_stats, generator_tokens)
    reward, reward_breakdown = compute_reward(
        pred_answer=pred_answer,
        gold_answer=gold_answer,
        total_tokens=int(final_token_stats["total_tokens"]),
        max_depth_reached=3,
        total_role_redundancy=0,
        reward_cfg=reward_cfg,
        benchmark=benchmark,
    )
    score, is_correct, extracted_pred = evaluate_prediction(
        pred_answer=pred_answer,
        gold_answer=gold_answer,
        benchmark=benchmark,
    )

    static_root = {
        "dataset": dataset_name,
        "problem_id": pid,
        "root_index": 0,
        "init_role_count": 3,
        "init_role_names": list(static_layers[0]["role_names"]),
        "init_candidate": "PLANNER_FREE_STATIC_3X3",
        "reward": reward,
        "reward_breakdown": reward_breakdown,
        "pred_answer": pred_answer,
        "raw_generator_output": raw_generator_output,
        "generator_prompt": generator_prompt,
        "gold_answer": gold_answer,
        "leaf_depth": 3,
        "prompt_tokens": final_token_stats["prompt_tokens"],
        "completion_tokens": final_token_stats["completion_tokens"],
        "total_tokens": final_token_stats["total_tokens"],
        **component_token_fields(final_token_stats),
        **worker_truncation_fields(final_token_stats),
        "controller_decision": "PLANNER_FREE_STATIC_3X3",
        "stop_reason": "STATIC_DEPTH_3_COMPLETE",
        **({"worker_trace": worker_trace} if save_worker_trace else {}),
    }
    init_invalid_summary = summarize_init_invalid_diagnostics([])
    init_invalid_summary.update({"fallback_count": 0, "fallback_rate": 0.0})
    adaptive_invalid_summary = summarize_adaptive_invalid_diagnostics([])

    prediction = {
        "dataset": dataset_name,
        "problem_index": problem_idx,
        "problem_id": pid,
        "source": str(problem.get("source", "") or ""),
        "level": level_text,
        "difficulty": difficulty_value,
        "subject": subject_text,
        "question": task_text,
        "gold_answer": gold_answer,
        "pred_answer": pred_answer,
        "raw_generator_output": raw_generator_output,
        "is_correct": int(is_correct),
        "score": float(score),
        "extracted_pred": str(extracted_pred),
        "best_reward": float(reward),
        "best_root_index": 0,
        "best_init_role_count": 3,
        "best_init_role_names": list(static_layers[0]["role_names"]),
        "best_prompt_tokens": int(final_token_stats["prompt_tokens"]),
        "best_completion_tokens": int(final_token_stats["completion_tokens"]),
        "best_total_tokens": int(final_token_stats["total_tokens"]),
        **component_token_fields(final_token_stats),
        "best_leaf_depth": 3,
        "init_retry_exhausted": False,
        "adaptive_retry_exhausted": False,
        "planner_retry_exhausted": False,
        "retry_exhaustion_events": [],
        "stop_reason": "STATIC_DEPTH_3_COMPLETE",
        "init_invalid_summary": init_invalid_summary,
        "adaptive_invalid_summary": adaptive_invalid_summary,
        "planner_truncated_prompt_records": [],
        "static_workflow": {
            "name": "planner_free_static_3x3",
            "planner_calls": 0,
            "layers": static_layers,
            "role_prompts": "one_shared_fixed_prompt",
            "routing": "full_connectivity",
        },
        **({"worker_trace": worker_trace} if save_worker_trace else {}),
        **worker_truncation_fields(final_token_stats),
    }
    rollout_record = {
        "dataset": dataset_name,
        "problem_index": problem_idx,
        "problem_id": pid,
        "question": task_text,
        "gold_answer": gold_answer,
        "root_candidate_results": [static_root],
        "best_root": static_root,
        "planner_truncated_prompt_records": [],
        "init_invalid_summary": init_invalid_summary,
        "init_invalid_diagnostics": [],
        "adaptive_invalid_summary": adaptive_invalid_summary,
        "adaptive_invalid_diagnostics": [],
        "init_retry_exhausted": False,
        "adaptive_retry_exhausted": False,
        "planner_retry_exhausted": False,
        "retry_exhaustion_events": [],
        "static_workflow": prediction["static_workflow"],
    }
    return {
        "dataset": dataset_name,
        "problem_index": problem_idx,
        "problem_id": pid,
        "is_correct": int(is_correct),
        "score": float(score),
        "extracted_pred": str(extracted_pred),
        "prediction": prediction,
        "rollout_record": rollout_record,
        "planner_records": [],
        "best_root": static_root,
        "init_invalid_summary": init_invalid_summary,
        "init_invalid_diagnostics": [],
        "adaptive_invalid_summary": adaptive_invalid_summary,
        "adaptive_invalid_diagnostics": [],
    }


# ============================================================
# Problem-level inference
# ============================================================

def run_one_inference_problem(
    dataset_name: str,
    problem_idx: int,
    problem: Dict[str, Any],
    num_problems: int,
    benchmark: Any,
    graph_num: int,
    planner_retry_rounds: int,
    planner_max_width: int,
    max_depth: int,
    subtree_agg: str,
    planner_cfg: Dict[str, Any],
    worker_cfg: Dict[str, Any],
    generator_cfg: Dict[str, Any],
    reward_cfg: Dict[str, Any],
    quiet: bool = False,
    ablation_mode: str = "none",
    save_worker_trace: bool = False,
) -> Dict[str, Any]:
    ablation_mode = normalize_ablation_mode(ablation_mode)
    if ablation_mode == "planner_free_static_3x3":
        return run_planner_free_static_3x3_problem(
            dataset_name=dataset_name,
            problem_idx=problem_idx,
            problem=problem,
            num_problems=num_problems,
            benchmark=benchmark,
            worker_cfg=worker_cfg,
            generator_cfg=generator_cfg,
            reward_cfg=reward_cfg,
            quiet=quiet,
            save_worker_trace=save_worker_trace,
        )

    force_full_connectivity = ablation_mode == "full_connectivity"
    force_expand_until_max_depth = ablation_mode == "fixed_depth_3"
    expected_role_count = 3 if ablation_mode == "fixed_width_3" else None
    use_shared_worker_prompt = ablation_mode == "shared_prompt"

    pid_raw = get_problem_id(problem, benchmark, problem_idx)
    pid = f"{dataset_name}:{pid_raw}"
    task_text = get_task_text(problem, benchmark)
    gold_answer = get_gold_answer(problem, benchmark)
    difficulty_value = parse_difficulty_value(
        problem.get("difficulty", None),
        problem.get("level", None),
    )
    level_text = str(problem.get("level", "") or "").strip()
    subject_text = str(
        problem.get("subject", problem.get("type", problem.get("topic", ""))) or ""
    ).strip()

    cprint(
        f"\n[Problem] dataset={dataset_name} index={problem_idx + 1}/{num_problems} pid={pid}",
        color="cyan",
    )

    if not quiet:
        print(short_text(task_text, 1000))

    init_invalid_diagnostics: List[Dict[str, Any]] = []
    init_candidates = generate_init_candidates_for_problem(
        problem=problem,
        benchmark=benchmark,
        planner_cfg=planner_cfg,
        graph_num=graph_num,
        retry_rounds=planner_retry_rounds,
        max_width=planner_max_width,
        ablation_mode=ablation_mode,
        expected_role_count=expected_role_count,
        invalid_diagnostics=init_invalid_diagnostics,
    )

    root_candidate_results = []
    planner_records_for_problem: List[Dict[str, Any]] = []
    adaptive_invalid_diagnostics: List[Dict[str, Any]] = []
    retry_exhaustions: List[Dict[str, Any]] = []

    for root_idx, init_cand in enumerate(init_candidates):
        parsed_init = init_cand.get("parsed")

        if parsed_init is None:
            parsed_init = parse_init_planner_output(
                init_cand.get("text", ""),
                max_width=planner_max_width,
            )

        if parsed_init is None:
            parsed_init = {
                "planning_reason": "Fallback used because Planner INIT output was invalid.",
                "planning_reasoning": "Fallback used because Planner INIT output was invalid.",
                "agent_roles": build_fallback_roles(
                    task_text=task_text,
                    count=int(expected_role_count or 1),
                ),
            }

        # Preserve an auditable copy of the Planner plan.  This must be made
        # before the execution-only worker-instruction intervention.
        planner_output_text = planner_dict_to_text(parsed_init, include_sources=False)
        if use_shared_worker_prompt:
            parsed_init = dict(parsed_init)
            parsed_init["agent_roles"] = normalize_shared_prompt_roles(
                role_cfgs=parsed_init.get("agent_roles", []) or [],
            )

        root_roles = parsed_init["agent_roles"]
        redundancy_root = count_role_redundancy(root_roles)

        init_token_meta = init_cand.get("token_meta", {})
        init_prompt = str(init_token_meta.get("init_prompt", "")).strip()
        if not init_prompt:
            init_prompt = append_ablation_prompt_constraint(
                build_init_prompt(task_text, max_width=planner_max_width),
                ablation_mode=ablation_mode,
                stage="INIT",
            )

        root_planner_record = {
            "dataset": dataset_name,
            "problem_id": pid,
            "problem_index": problem_idx,
            "stage": "INIT",
            "layer_index": 1,
            "role_count": len(root_roles),
            "role_names": [
                str(role.get("role_name", "") or "")
                for role in root_roles
                if isinstance(role, dict)
            ],
            "worker_instruction_prompt_overridden": use_shared_worker_prompt,
            "root_index": root_idx,
            "candidate_index": root_idx,
            "state_signature": stable_hash(init_prompt),
            "prompt": init_prompt,
            "planner_output": planner_output_text,
            "raw_planner_output": init_token_meta.get("raw_text", init_cand.get("text", "")),
            "prompt_tokens": int(init_token_meta.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(init_token_meta.get("completion_tokens", 0) or 0),
            "total_tokens": int(init_token_meta.get("total_tokens", 0) or 0),
            "reward": None,
            "reward_breakdown": None,
            "action": "INIT",
            "retry_idx": int(init_token_meta.get("retry_idx", 0) or 0),
            "invalid_attempts": int(init_token_meta.get("invalid_attempts", 0) or 0),
            "fallback": bool(init_token_meta.get("fallback", False)),
            "valid_parse": bool(init_token_meta.get("valid_parse", True)),
        }

        inbox_map = {r["role_name"]: "" for r in root_roles}

        first_layer_outputs, worker_tokens = execute_layer(
            task_text=task_text,
            role_cfgs=root_roles,
            inbox_map=inbox_map,
            worker_cfg=worker_cfg,
            benchmark=benchmark,
            gold_answer=gold_answer,
            include_role_name_in_system_prompt=not use_shared_worker_prompt,
        )

        if not quiet:
            print_planner_roles("INIT", 1, parsed_init)
            print_layer_outputs(1, first_layer_outputs)

        init_token_stats = {
            "prompt_tokens": int(init_token_meta.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(init_token_meta.get("completion_tokens", 0) or 0),
            "total_tokens": int(init_token_meta.get("total_tokens", 0) or 0),
            "planner_prompt_tokens": int(init_token_meta.get("prompt_tokens", 0) or 0),
            "planner_completion_tokens": int(init_token_meta.get("completion_tokens", 0) or 0),
            "planner_total_tokens": int(init_token_meta.get("total_tokens", 0) or 0),
        }

        root_token_stats = merge_token_stats(init_token_stats, worker_tokens)

        planner_records_local: List[Dict[str, Any]] = []
        root_invalid_before = len(adaptive_invalid_diagnostics)

        result = rollout_from_state(
            task_text=task_text,
            gold_answer=gold_answer,
            current_layer_outputs=first_layer_outputs,
            layer_index=1,
            max_depth=max_depth,
            planner_cfg=planner_cfg,
            worker_cfg=worker_cfg,
            generator_cfg=generator_cfg,
            reward_cfg=reward_cfg,
            benchmark=benchmark,
            planner_records=planner_records_local,
            accumulated_token_stats=root_token_stats,
            accumulated_redundancy=redundancy_root,
            subtree_agg=subtree_agg,
            is_inference=True,
            adaptive_invalid_diagnostics=adaptive_invalid_diagnostics,
            retry_exhaustions=retry_exhaustions,
            force_full_connectivity=force_full_connectivity,
            force_expand_until_max_depth=force_expand_until_max_depth,
            expected_expand_role_count=expected_role_count,
            use_shared_worker_prompt=use_shared_worker_prompt,
            capture_worker_trace=save_worker_trace,
            worker_trace=(
                [make_worker_trace_layer(1, first_layer_outputs)]
                if save_worker_trace
                else None
            ),
        )
        root_adaptive_invalid_summary = summarize_adaptive_invalid_diagnostics(
            adaptive_invalid_diagnostics[root_invalid_before:]
        )

        root_planner_record["reward"] = result["reward"]
        root_planner_record["reward_breakdown"] = result.get("reward_breakdown", {})
        planner_records_local.append(root_planner_record)

        for rec in planner_records_local:
            rec.setdefault("dataset", dataset_name)
            rec.setdefault("problem_id", pid)
            rec.setdefault("problem_index", problem_idx)

        planner_records_for_problem.extend(planner_records_local)

        root_candidate_results.append({
            "dataset": dataset_name,
            "problem_id": pid,
            "root_index": root_idx,
            "init_role_count": len(root_roles),
            "init_role_names": [
                str(role.get("role_name", "") or "")
                for role in root_roles
                if isinstance(role, dict)
            ],
            "init_candidate": planner_dict_to_text(parsed_init, include_sources=False),
            "reward": result["reward"],
            "reward_breakdown": result.get("reward_breakdown", {}),
            "pred_answer": result.get("pred_answer", "INVALID"),
            "raw_generator_output": result.get("raw_generator_output", ""),
            "generator_prompt": result.get("generator_prompt", ""),
            "gold_answer": gold_answer,
            "leaf_depth": result.get("leaf_depth", 1),
            "prompt_tokens": result.get("prompt_tokens", 0),
            "completion_tokens": result.get("completion_tokens", 0),
            "total_tokens": result.get("total_tokens", 0),
            **component_token_fields(result),
            **worker_truncation_fields(result),
            "adaptive_invalid_summary": root_adaptive_invalid_summary,
            "controller_decision": result.get("controller_decision", ""),
            "stop_reason": result.get("adaptive_action", result.get("controller_decision", "")),
            **(
                {"worker_trace": result.get("worker_trace", [])}
                if save_worker_trace
                else {}
            ),
        })

    best_root = max(root_candidate_results, key=lambda x: x["reward"])

    score, is_correct, extracted_pred = evaluate_prediction(
        pred_answer=best_root["pred_answer"],
        gold_answer=gold_answer,
        benchmark=benchmark,
    )
    adaptive_invalid_summary = summarize_adaptive_invalid_diagnostics(
        adaptive_invalid_diagnostics
    )
    init_invalid_summary = summarize_init_invalid_diagnostics(
        init_invalid_diagnostics
    )
    init_invalid_summary["fallback_count"] = sum(
        1
        for cand in init_candidates
        if bool((cand.get("token_meta", {}) or {}).get("fallback", False))
    )
    init_invalid_summary["fallback_rate"] = (
        init_invalid_summary["fallback_count"] / max(1, len(init_candidates))
    )
    init_retry_exhausted = any(
        bool((cand.get("token_meta", {}) or {}).get("retry_exhausted", False))
        for cand in init_candidates
    )
    adaptive_retry_exhausted = bool(retry_exhaustions)
    planner_retry_exhausted = init_retry_exhausted or adaptive_retry_exhausted
    planner_truncated_prompt_records = []
    for diagnostic in init_invalid_diagnostics + adaptive_invalid_diagnostics:
        prompt_record = diagnostic.get("prompt_record", {}) or {}
        if not prompt_record:
            continue
        item = dict(prompt_record)
        item.update({
            "reason": str(diagnostic.get("reason", "") or ""),
            "generation": diagnostic.get("generation", {}) or {},
            "candidate_index": int(diagnostic.get("candidate_index", 0) or 0),
            "retry_idx": int(diagnostic.get("retry_idx", 0) or 0),
        })
        planner_truncated_prompt_records.append(item)

    prediction = {
        "dataset": dataset_name,
        "problem_index": problem_idx,
        "problem_id": pid,
        "source": str(problem.get("source", "") or ""),
        "level": level_text,
        "difficulty": difficulty_value,
        "subject": subject_text,
        "question": task_text,
        "gold_answer": gold_answer,
        "pred_answer": best_root["pred_answer"],
        "raw_generator_output": best_root.get("raw_generator_output", ""),
        "is_correct": int(is_correct),
        "score": float(score),
        "extracted_pred": str(extracted_pred),
        "best_reward": float(best_root["reward"]),
        "best_root_index": int(best_root.get("root_index", 0) or 0),
        "best_init_role_count": int(best_root.get("init_role_count", 0) or 0),
        "best_init_role_names": [
            str(x)
            for x in best_root.get("init_role_names", []) or []
            if str(x).strip()
        ],
        "best_prompt_tokens": int(best_root.get("prompt_tokens", 0) or 0),
        "best_completion_tokens": int(best_root.get("completion_tokens", 0) or 0),
        "best_total_tokens": int(best_root.get("total_tokens", 0) or 0),
        **component_token_fields(best_root),
        "best_leaf_depth": int(best_root.get("leaf_depth", 0) or 0),
        "init_retry_exhausted": init_retry_exhausted,
        "adaptive_retry_exhausted": adaptive_retry_exhausted,
        "planner_retry_exhausted": planner_retry_exhausted,
        "retry_exhaustion_events": retry_exhaustions,
        "stop_reason": best_root.get("stop_reason", ""),
        "init_invalid_summary": init_invalid_summary,
        "adaptive_invalid_summary": adaptive_invalid_summary,
        "planner_truncated_prompt_records": planner_truncated_prompt_records,
        **(
            {"worker_trace": best_root.get("worker_trace", [])}
            if save_worker_trace
            else {}
        ),
        **worker_truncation_fields(best_root),
    }

    rollout_record = {
        "dataset": dataset_name,
        "problem_index": problem_idx,
        "problem_id": pid,
        "question": task_text,
        "gold_answer": gold_answer,
        "root_candidate_results": root_candidate_results,
        "best_root": best_root,
        "planner_truncated_prompt_records": planner_truncated_prompt_records,
        "init_invalid_summary": init_invalid_summary,
        "init_invalid_diagnostics": init_invalid_diagnostics,
        "adaptive_invalid_summary": adaptive_invalid_summary,
        "adaptive_invalid_diagnostics": adaptive_invalid_diagnostics,
        "init_retry_exhausted": init_retry_exhausted,
        "adaptive_retry_exhausted": adaptive_retry_exhausted,
        "planner_retry_exhausted": planner_retry_exhausted,
        "retry_exhaustion_events": retry_exhaustions,
    }

    return {
        "dataset": dataset_name,
        "problem_index": problem_idx,
        "problem_id": pid,
        "is_correct": int(is_correct),
        "score": float(score),
        "extracted_pred": str(extracted_pred),
        "prediction": prediction,
        "rollout_record": rollout_record,
        "planner_records": planner_records_for_problem,
        "best_root": best_root,
        "init_invalid_summary": init_invalid_summary,
        "init_invalid_diagnostics": init_invalid_diagnostics,
        "adaptive_invalid_summary": adaptive_invalid_summary,
        "adaptive_invalid_diagnostics": adaptive_invalid_diagnostics,
    }


# ============================================================
# Benchmark / data path
# ============================================================

def build_benchmark(
    dataset_name: str,
    benchmark_package: str = "dhcg.benchmarks",
):
    bench_dic = dhcg.params.bench_dic

    if dataset_name not in bench_dic:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}. Available: {list(bench_dic.keys())}"
        )

    sub_path = bench_dic[dataset_name]["benchmark_name"]
    benchmark_package = str(benchmark_package or "dhcg.benchmarks").strip().rstrip(".")
    if not benchmark_package:
        raise ValueError("--benchmark_package cannot be empty")

    benchmark_module_path = f"{benchmark_package}.{sub_path}"
    module = importlib.import_module(benchmark_module_path)
    benchmark_cls = getattr(module, bench_dic[dataset_name]["module_name"])
    benchmark = benchmark_cls(name=dataset_name, file_path="data", log_path="")

    return benchmark, sub_path


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Pure inference script for the hierarchical multi-agent Planner. "
            "Planner prompts use strict JSON format. "
            "Strictly validates source_role_names / final_source_role_names. "
            "If role names do not match previous-layer roles, retry Planner instead of falling back to all connections."
        )
    )

    parser.add_argument("--datasets", type=str, required=True)
    parser.add_argument(
        "--data_files",
        type=str,
        default="",
        help="Comma-separated JSONL paths aligned with --datasets. Defaults to data/eval/<benchmark>_test.jsonl.",
    )
    parser.add_argument("--epoch", type=str, default="test")
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument(
        "--benchmark_package",
        type=str,
        default="dhcg.benchmarks",
        help="Python package containing the bundled benchmark adapters.",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/inference")
    parser.add_argument("--max_problems_per_dataset", type=int, default=None)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--problem_concurrency", type=int, default=1)
    parser.add_argument("--worker_concurrency", type=int, default=4)
    parser.add_argument(
        "--save_worker_trace",
        action="store_true",
        help=(
            "Save every worker role output on the selected inference path into each "
            "prediction. Disabled by default because full traces can be large."
        ),
    )
    parser.add_argument(
        "--final_debug_examples",
        type=int,
        default=1,
        help=(
            "Write this many final generator debug examples per dataset after evaluation. "
            "Uses incorrect predictions first; set 0 to disable; set -1 to write all predictions."
        ),
    )
    parser.add_argument(
        "--final_debug_chars",
        type=int,
        default=2000,
        help="Deprecated; final generator debug records are written to JSONL with full raw output.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed passed through extra_body to OpenAI-compatible backends such as vLLM.",
    )
    parser.add_argument(
        "--ablation_mode",
        default="none",
        help=(
            "Topology ablation: none, full_connectivity (ignore Planner routing and pass all "
            "previous roles to every worker/generator), fixed_depth_3 (force exactly three "
            "worker layers), fixed_width_3 (force exactly three roles in every worker layer), "
            "or planner_free_static_3x3 (fixed 3x3 roles/prompts, full connectivity, no Planner)."
            " Use shared_prompt to leave every Planner input/output, role name, depth, and routing "
            "unchanged internally, while workers receive only one shared instruction prompt."
        ),
    )
    parser.add_argument(
        "--fail_on_planner_retry_exhaustion",
        action="store_true",
        help="Return a non-zero exit code if any problem exhausts planner retries.",
    )

    args = parser.parse_args()
    args.ablation_mode = normalize_ablation_mode(args.ablation_mode)

    dataset_names = split_csv(args.datasets)
    data_files = split_csv(args.data_files)

    if not dataset_names:
        raise ValueError("--datasets cannot be empty")

    if data_files and len(data_files) != len(dataset_names):
        raise ValueError("--data_files must have the same number of paths as --datasets")

    # Check all requested inputs before spending inference time on the first one.
    for i, dataset in enumerate(dataset_names):
        if dataset not in dhcg.params.bench_dic:
            parser.error(f"Unknown dataset {dataset!r}; choices: {', '.join(dhcg.params.bench_dic)}")
        stem = dhcg.params.bench_dic[dataset]["benchmark_name"]
        path = data_files[i] if data_files else f"data/eval/{stem}_test.jsonl"
        if not os.path.isfile(path):
            parser.error(f"Missing {path}. See README: Prepare the evaluation data.")

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    if "CUDA_VISIBLE_DEVICES" in config:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(config["CUDA_VISIBLE_DEVICES"])

    planner_cfg = dict(config.get("planner", {}))
    worker_cfg = dict(config.get("worker", config.get("executor", {})))
    generator_cfg = dict(config.get("generator", worker_cfg))
    rollout_cfg = dict(config.get("rollout", {}))
    reward_cfg = dict(config.get("reward", {}))
    base_python_tool_cfg = merge_python_tool_config(
        (config.get("tools", {}) or {}).get("python", {}),
        worker_cfg,
    )
    base_code_feedback_cfg = dict((config.get("tools", {}) or {}).get("code_feedback", {}) or {})

    apply_reproducibility_overrides(
        planner_cfg=planner_cfg,
        worker_cfg=worker_cfg,
        generator_cfg=generator_cfg,
        deterministic=False,
        seed=args.seed,
    )

    for name, cfg in [
        ("planner", planner_cfg),
        ("worker", worker_cfg),
        ("generator", generator_cfg),
    ]:
        for k in ["base_url", "model"]:
            if k not in cfg:
                raise ValueError(f"Missing {name} config field: {k}")

    graph_num = 1
    planner_cfg["expand_num_inference"] = 1

    if args.worker_concurrency is not None:
        worker_cfg["concurrency"] = int(args.worker_concurrency)

    problem_concurrency = max(1, int(args.problem_concurrency))

    if problem_concurrency > 1:
        cprint(
            f"[WARNING] Problem-level concurrency enabled: {problem_concurrency}. "
            "Logs may interleave and API/vLLM load will increase.",
            color="yellow",
        )

    max_depth = int(rollout_cfg.get("max_depth", 4))
    subtree_agg = str(rollout_cfg.get("subtree_agg", "mean")).strip().lower()
    planner_retry_rounds = int(planner_cfg.get("retry_rounds", 5))
    planner_max_width = int(planner_cfg.get("max_width", 5))

    if args.ablation_mode in {"fixed_depth_3", "planner_free_static_3x3"}:
        max_depth = 3
    if args.ablation_mode in {"fixed_width_3", "planner_free_static_3x3"}:
        planner_max_width = 3
        planner_cfg["max_width"] = 3

    cprint(
        f"[Ablation] mode={args.ablation_mode} | effective_max_depth={max_depth} "
        f"| effective_max_width={planner_max_width}",
        color="cyan",
    )

    ensure_directory_exists(args.output_dir)

    pred_out = os.path.join(args.output_dir, f"inference_predictions-mixed-{args.epoch}.json")
    planner_records_out = os.path.join(args.output_dir, f"inference_planner_records-mixed-{args.epoch}.jsonl")
    truncated_prompts_out = os.path.join(args.output_dir, f"inference_truncated_prompts-mixed-{args.epoch}.jsonl")
    final_debug_out = os.path.join(args.output_dir, f"inference_final_generator_debug-mixed-{args.epoch}.jsonl")
    summary_out = os.path.join(args.output_dir, f"inference_summary-mixed-{args.epoch}.json")
    with open(final_debug_out, "w", encoding="utf-8"):
        pass

    all_planner_records: List[Dict[str, Any]] = []
    all_predictions: List[Dict[str, Any]] = []
    final_generator_debug_records: List[Dict[str, Any]] = []

    total_correct = 0
    total_score = 0.0
    total_count = 0
    dataset_summaries: Dict[str, Dict[str, Any]] = {}

    def get_effective_sampling() -> Dict[str, Dict[str, Any]]:
        def sampling_for(cfg: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "temperature": get_cfg_float(cfg, ["temperature"], 0.0),
                "top_p": get_cfg_float(cfg, ["top_p", "topp", "topP"], 1.0),
                "top_k": get_cfg_optional_int(cfg, ["top_k", "topK", "topk"]),
                "frequency_penalty": get_cfg_optional_float(
                    cfg, ["frequency_penalty", "frequencyPenalty"]
                ),
                "presence_penalty": get_cfg_optional_float(
                    cfg, ["presence_penalty", "presencePenalty"]
                ),
                "repetition_penalty": get_cfg_optional_float(
                    cfg, ["repetition_penalty", "repetitionPenalty"]
                ),
                "seed": (cfg.get("extra_body", {}) or {}).get("seed"),
            }

        return {
            "planner": sampling_for(planner_cfg),
            "worker": sampling_for(worker_cfg),
            "generator": sampling_for(generator_cfg),
        }

    def collect_truncated_prompt_records() -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []

        for pred in all_predictions:
            base = {
                "dataset": pred.get("dataset", ""),
                "problem_index": int(pred.get("problem_index", -1) or -1),
                "problem_id": pred.get("problem_id", ""),
            }

            for item in pred.get("planner_truncated_prompt_records", []) or []:
                record = dict(base)
                record.update(dict(item or {}))
                records.append(record)

            for item in pred.get("worker_truncated_prompt_records", []) or []:
                record = dict(base)
                record.update(dict(item or {}))
                records.append(record)

        return records

    def save_partial():
        dump_jsonl(all_planner_records, planner_records_out)
        truncated_prompt_records = collect_truncated_prompt_records()
        dump_jsonl(truncated_prompt_records, truncated_prompts_out)
        dump_jsonl(final_generator_debug_records, final_debug_out)

        with open(pred_out, "w", encoding="utf-8") as f:
            json.dump(all_predictions, f, ensure_ascii=False, indent=2)

        summary = {
            "mode": "pure_inference_json_planner_strict_source_retry",
            "ablation": {
                "mode": args.ablation_mode,
                "full_connectivity": args.ablation_mode in {
                    "full_connectivity", "planner_free_static_3x3"
                },
                "fixed_depth": (
                    3 if args.ablation_mode in {"fixed_depth_3", "planner_free_static_3x3"}
                    else None
                ),
                "fixed_role_count_per_layer": (
                    3 if args.ablation_mode in {"fixed_width_3", "planner_free_static_3x3"}
                    else None
                ),
                "planner_free": args.ablation_mode == "planner_free_static_3x3",
                "fixed_role_prompts": args.ablation_mode == "planner_free_static_3x3",
                "shared_worker_prompt": args.ablation_mode == "shared_prompt",
                "planner_inputs_unchanged": args.ablation_mode == "shared_prompt",
                "planner_role_fields_preserved": args.ablation_mode == "shared_prompt",
                "worker_role_name_in_system_prompt": args.ablation_mode != "shared_prompt",
                "routing_behavior": (
                    "Every next-layer worker receives every previous-layer output; "
                    "the final generator receives every current-layer output."
                    if args.ablation_mode in {"full_connectivity", "planner_free_static_3x3"}
                    else "Planner-selected sparse routing and final-source selection."
                ),
            },
            "datasets": dataset_names,
            "data_files": data_files,
            "epoch": args.epoch,
            "config_path": args.config,
            "benchmark_package": args.benchmark_package,
            "worker_trace_saved": bool(args.save_worker_trace),

            "num_problems": total_count,
            "accuracy": total_correct / max(1, total_count),
            "average_score": total_score / max(1, total_count),
            "average_score_from_predictions": (
                sum(float(x.get("score", 0.0)) for x in all_predictions)
                / max(1, total_count)
            ),

            "graph_num": graph_num,
            "expand_num_inference": int(planner_cfg.get("expand_num_inference", 1)),
            "max_depth": max_depth,
            "planner_retry_rounds": planner_retry_rounds,
            "max_width": planner_max_width,
            "problem_concurrency": problem_concurrency,
            "worker_concurrency": int(worker_cfg.get("concurrency", worker_cfg.get("max_workers", 1))),
            "deterministic": False,
            "seed": args.seed,
            "effective_sampling": get_effective_sampling(),
            "python_tool": {
                "requested_enabled": bool(base_python_tool_cfg.get("enabled", False)),
                "datasets": base_python_tool_cfg.get("datasets", []),
                "timeout": int(base_python_tool_cfg.get("timeout", 5)),
                "max_executable_calls": int(base_python_tool_cfg.get("max_executable_calls", 1)),
                "max_code_chars": int(base_python_tool_cfg.get("max_code_chars", 4000)),
                "max_output_chars": int(base_python_tool_cfg.get("max_output_chars", 4000)),
                "enable_on_code_datasets": bool(base_python_tool_cfg.get("enable_on_code_datasets", False)),
                "wrapper_policy": (
                    "Inject the PYTHON execution protocol only for roles whose instruction_prompt explicitly requests Python; "
                    "execute ordinary Markdown python code blocks from those roles; "
                    "tagged PYTHON wrappers are accepted only as a fallback; "
                    "skip code datasets by default because candidate code blocks are tested by code_feedback."
                ),
            },
            "code_feedback": {
                "requested_enabled": bool(base_code_feedback_cfg.get("enabled", False)),
                "datasets": base_code_feedback_cfg.get("datasets", []),
                "timeout": int(base_code_feedback_cfg.get("timeout", 15)),
                "max_candidates_per_role": int(base_code_feedback_cfg.get("max_candidates_per_role", 1)),
                "max_feedback_chars": int(base_code_feedback_cfg.get("max_feedback_chars", 2000)),
                "policy": (
                    "For code datasets, extract worker Python code blocks containing the required entry_point, "
                    "run public tests when available, and append concise feedback to that worker output."
                ),
            },

            "planner_output_format": "json",
            "strict_source_policy": {
                "enabled": True,
                "behavior": (
                    "Planner source names are validated before execution. The full_connectivity ablation then "
                    "deliberately overrides valid Planner routing with all previous-layer outputs; all other modes "
                    "execute the validated sparse routing."
                ),
            },

            "num_planner_records": len(all_planner_records),
            "num_truncated_prompt_records": len(truncated_prompt_records),
            "truncated_prompts_path": truncated_prompts_out,
            "num_final_generator_debug_records": len(final_generator_debug_records),
            "final_generator_debug_path": final_debug_out,
            "dataset_summaries": dataset_summaries,

            "total_prompt_tokens": sum(int(x.get("best_prompt_tokens", 0) or 0) for x in all_predictions),
            "total_completion_tokens": sum(int(x.get("best_completion_tokens", 0) or 0) for x in all_predictions),
            "total_tokens": sum(int(x.get("best_total_tokens", 0) or 0) for x in all_predictions),
            "component_tokens": summarize_component_tokens_from_predictions(all_predictions),
            "worker_truncation": summarize_worker_truncation_from_predictions(all_predictions),
            "generator_truncation": summarize_generator_truncation_from_predictions(
                all_predictions
            ),
            "planner_invalid_retries": summarize_planner_invalid_from_predictions(all_predictions),
            "planner_retry_exhaustion": summarize_planner_retry_exhaustion_from_predictions(
                all_predictions
            ),
            "init_invalid_retries": summarize_init_invalid_from_predictions(all_predictions),
            "adaptive_invalid_retries": summarize_adaptive_invalid_from_predictions(all_predictions),
            "planner_role_count_distribution": summarize_role_count_distribution_from_planner_records(
                all_planner_records
            ),
            "first_layer_role_count_accuracy": summarize_first_layer_role_count_accuracy(
                all_predictions
            ),
            "difficulty_adaptation": summarize_difficulty_adaptation(all_predictions),
        }

        summary["avg_prompt_tokens_per_problem"] = summary["total_prompt_tokens"] / max(1, total_count)
        summary["avg_completion_tokens_per_problem"] = summary["total_completion_tokens"] / max(1, total_count)
        summary["avg_total_tokens_per_problem"] = summary["total_tokens"] / max(1, total_count)

        with open(summary_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        return summary

    sampling_snapshot = get_effective_sampling()
    cprint(
        "[Sampling] "
        f"planner(temp={sampling_snapshot['planner']['temperature']}, top_p={sampling_snapshot['planner']['top_p']}, top_k={sampling_snapshot['planner']['top_k']}, freq_penalty={sampling_snapshot['planner']['frequency_penalty']}, seed={sampling_snapshot['planner']['seed']}) | "
        f"worker(temp={sampling_snapshot['worker']['temperature']}, top_p={sampling_snapshot['worker']['top_p']}, top_k={sampling_snapshot['worker']['top_k']}, freq_penalty={sampling_snapshot['worker']['frequency_penalty']}, seed={sampling_snapshot['worker']['seed']}) | "
        f"generator(temp={sampling_snapshot['generator']['temperature']}, top_p={sampling_snapshot['generator']['top_p']}, top_k={sampling_snapshot['generator']['top_k']}, freq_penalty={sampling_snapshot['generator']['frequency_penalty']}, seed={sampling_snapshot['generator']['seed']})",
        color="cyan",
    )

    if (
        sampling_snapshot["planner"]["temperature"] > 0.0
        and graph_num == 1
        and int(planner_cfg.get("expand_num_inference", 1)) == 1
    ):
        cprint(
            "[WARNING] Planner is stochastic while only one planning path is evaluated. "
                "Sampling parameters are read from planner/worker/generator config; use --seed only when the backend supports it.",
            color="yellow",
        )

    for ds_idx, dataset_name in enumerate(dataset_names):
        benchmark, sub_path = build_benchmark(
            dataset_name,
            benchmark_package=args.benchmark_package,
        )
        worker_cfg_for_dataset = dict(worker_cfg)
        worker_cfg_for_dataset["python_tool"] = make_python_tool_config(
            base_python_tool_cfg,
            dataset_name=dataset_name,
        )
        worker_cfg_for_dataset["code_feedback"] = make_code_feedback_config(
            base_code_feedback_cfg,
            dataset_name=dataset_name,
        )

        file_path = data_files[ds_idx] if data_files else f"data/eval/{sub_path}_test.jsonl"
        data = load_jsonl(file_path)

        if args.max_problems_per_dataset is not None and args.max_problems_per_dataset > 0:
            data = data[: args.max_problems_per_dataset]

        cprint("=" * 100, color="cyan")
        cprint(
            f"[Dataset] {dataset_name} | package={args.benchmark_package} | "
            f"file={file_path} | test problems={len(data)}",
            color="cyan",
        )
        cprint(
            f"[PythonTool] dataset={dataset_name} enabled={worker_cfg_for_dataset['python_tool']['enabled']} "
            f"timeout={worker_cfg_for_dataset['python_tool']['timeout']}s",
            color="cyan",
        )
        cprint(
            f"[CodeFeedback] dataset={dataset_name} enabled={worker_cfg_for_dataset['code_feedback']['enabled']} "
            f"timeout={worker_cfg_for_dataset['code_feedback']['timeout']}s",
            color="cyan",
        )
        cprint("=" * 100, color="cyan")

        ds_correct = 0
        ds_score = 0.0
        ds_count = 0
        ds_planner_before = len(all_planner_records)
        ds_predictions_before = len(all_predictions)

        def handle_problem_result(problem_result: Dict[str, Any]) -> None:
            nonlocal total_correct, total_score, total_count
            nonlocal ds_correct, ds_score, ds_count

            all_planner_records.extend(problem_result["planner_records"])
            all_predictions.append(problem_result["prediction"])

            is_correct = int(problem_result["is_correct"])
            score = float(problem_result.get("score", problem_result["prediction"].get("score", is_correct)))

            total_correct += is_correct
            total_score += score
            total_count += 1

            ds_correct += is_correct
            ds_score += score
            ds_count += 1

            best_root = problem_result["best_root"]
            final_debug_count = int(args.final_debug_examples or 0)
            if final_debug_count < 0:
                reason = "incorrect" if is_correct == 0 else "correct"
                debug_record = make_generator_debug_example(
                    problem_result["prediction"],
                    label=f"{dataset_name}:{reason}:{ds_count - 1}",
                )
                final_generator_debug_records.append(debug_record)
                append_jsonl(debug_record, final_debug_out)

            cprint(
                f"[Done] dataset={dataset_name} pid={problem_result['problem_id']} "
                f"pred={best_root['pred_answer']} gold={best_root['gold_answer']} "
                f"correct={is_correct} score={score:.4f} "
                f"running_acc={total_correct / max(1, total_count):.4f} "
                f"running_score={total_score / max(1, total_count):.4f}",
                color="yellow",
            )

            if args.save_every and total_count % max(1, args.save_every) == 0:
                summary = save_partial()
                cprint(
                    f"[Partial Save] problems={summary['num_problems']} "
                    f"acc={summary['accuracy']:.4f} "
                    f"avg_score={summary['average_score']:.4f} -> {pred_out}",
                    color="green",
                )

        if problem_concurrency <= 1:
            for problem_idx, problem in enumerate(data):
                try:
                    problem_result = run_one_inference_problem(
                        dataset_name=dataset_name,
                        problem_idx=problem_idx,
                        problem=problem,
                        num_problems=len(data),
                        benchmark=benchmark,
                        graph_num=graph_num,
                        planner_retry_rounds=planner_retry_rounds,
                        planner_max_width=planner_max_width,
                        max_depth=max_depth,
                        subtree_agg=subtree_agg,
                        planner_cfg=planner_cfg,
                        worker_cfg=worker_cfg_for_dataset,
                        generator_cfg=generator_cfg,
                        reward_cfg=reward_cfg,
                        quiet=args.quiet,
                        ablation_mode=args.ablation_mode,
                        save_worker_trace=args.save_worker_trace,
                    )
                    handle_problem_result(problem_result)
                except Exception as e:
                    cprint(
                        f"[ERROR] dataset={dataset_name} problem={problem_idx + 1}/{len(data)} failed: {repr(e)}",
                        color="red",
                    )
        else:
            with ThreadPoolExecutor(max_workers=problem_concurrency) as executor:
                futures = {
                    executor.submit(
                        run_one_inference_problem,
                        dataset_name,
                        problem_idx,
                        problem,
                        len(data),
                        benchmark,
                        graph_num,
                        planner_retry_rounds,
                        planner_max_width,
                        max_depth,
                        subtree_agg,
                        planner_cfg,
                        worker_cfg_for_dataset,
                        generator_cfg,
                        reward_cfg,
                        args.quiet,
                        args.ablation_mode,
                        args.save_worker_trace,
                    ): problem_idx
                    for problem_idx, problem in enumerate(data)
                }

                for future in as_completed(futures):
                    problem_idx = futures[future]
                    try:
                        problem_result = future.result()
                    except Exception as e:
                        cprint(
                            f"[ERROR] dataset={dataset_name} problem={problem_idx + 1}/{len(data)} failed: {repr(e)}",
                            color="red",
                        )
                        continue

                    handle_problem_result(problem_result)

        dataset_summaries[dataset_name] = {
            "file_path": file_path,
            "num_requested": len(data),
            "num_failed": len(data) - ds_count,
            "num_problems": ds_count,
            "accuracy": ds_correct / max(1, ds_count),
            "average_score": ds_score / max(1, ds_count),
            "component_tokens": summarize_component_tokens_from_predictions(
                all_predictions[ds_predictions_before:]
            ),
            "planner_records_added": len(all_planner_records) - ds_planner_before,
            "python_tool_enabled": bool(worker_cfg_for_dataset["python_tool"].get("enabled", False)),
            "code_feedback_enabled": bool(worker_cfg_for_dataset["code_feedback"].get("enabled", False)),
            "worker_truncation": summarize_worker_truncation_from_predictions(
                all_predictions[ds_predictions_before:]
            ),
            "generator_truncation": summarize_generator_truncation_from_predictions(
                all_predictions[ds_predictions_before:]
            ),
            "planner_invalid_retries": summarize_planner_invalid_from_predictions(
                all_predictions[ds_predictions_before:]
            ),
            "planner_retry_exhaustion": summarize_planner_retry_exhaustion_from_predictions(
                all_predictions[ds_predictions_before:]
            ),
            "init_invalid_retries": summarize_init_invalid_from_predictions(
                all_predictions[ds_predictions_before:]
            ),
            "adaptive_invalid_retries": summarize_adaptive_invalid_from_predictions(
                all_predictions[ds_predictions_before:]
            ),
            "planner_role_count_distribution": summarize_role_count_distribution_from_planner_records(
                all_planner_records[ds_planner_before:]
            ),
            "first_layer_role_count_accuracy": summarize_first_layer_role_count_accuracy(
                all_predictions[ds_predictions_before:]
            ),
            "difficulty_adaptation": summarize_difficulty_adaptation(
                all_predictions[ds_predictions_before:]
            ),
        }

        final_debug_count = int(args.final_debug_examples or 0)
        if final_debug_count > 0:
            ds_predictions = all_predictions[ds_predictions_before:]
            incorrect_predictions = [
                pred for pred in ds_predictions
                if int(pred.get("is_correct", 0) or 0) == 0
            ]
            debug_pool = (incorrect_predictions or list(reversed(ds_predictions)))[:final_debug_count]

            for debug_idx, pred in enumerate(debug_pool):
                reason = "incorrect" if incorrect_predictions else "latest"
                debug_record = make_generator_debug_example(
                    pred,
                    label=f"{dataset_name}:{reason}:{debug_idx}",
                )
                final_generator_debug_records.append(debug_record)
                append_jsonl(debug_record, final_debug_out)

    summary = save_partial()

    cprint("=" * 100, color="green")
    cprint(
        f"Pure inference done. problems={summary['num_problems']} "
        f"accuracy={summary['accuracy']:.4f} average_score={summary['average_score']:.4f}",
        color="green",
    )
    cprint(f"Saved planner records to: {planner_records_out}", color="green")
    cprint(f"Saved truncated prompts to: {truncated_prompts_out}", color="green")
    cprint(f"Saved predictions to: {pred_out}", color="green")
    cprint(f"Saved summary to: {summary_out}", color="green")

    incomplete = {name: s["num_failed"] for name, s in dataset_summaries.items()
                  if s["num_failed"] or not s["num_requested"]}
    if incomplete:
        raise SystemExit(f"Incomplete evaluation (missing results by dataset): {incomplete}. "
                         "Partial outputs were saved; do not report these scores as a full run.")

    exhaustion = summary.get("planner_retry_exhaustion", {}) or {}
    exhausted_count = int(exhaustion.get("total_exhausted_problems", 0) or 0)
    if exhausted_count:
        cprint(
            f"Planner retry exhaustion detected: problems={exhausted_count} "
            f"init={exhaustion.get('init_exhausted_problems', 0)} "
            f"adaptive={exhaustion.get('adaptive_exhausted_problems', 0)}",
            color="yellow",
        )
        if args.fail_on_planner_retry_exhaustion:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
