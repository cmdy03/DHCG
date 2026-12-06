#!/usr/bin/env python
# -*- coding: utf-8 -*-

import re
from typing import Any, Dict, List, Optional, Tuple


CODE_FEEDBACK_DATASETS = {
    "humaneval",
    "mbpp",
    "bigcodebench",
    "apps",
    "taco",
    "codecontests",
    "codeforces-cots",
    "codeforces_cots",
    "code",
    "apps_humaneval_like",
    "synthetic_humaneval_like",
    "synthetic_mbpp_like",
    "kodcode",
    "mixed_wrong",
}

_CODE_BLOCK_RE = re.compile(
    r"```(?:python|py)?\s*\n?(?P<code>.*?)```",
    flags=re.IGNORECASE | re.DOTALL,
)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(x).strip() for x in value if str(x).strip()]
    return [x.strip() for x in str(value).split(",") if x.strip()]


def _truncate(text: str, max_chars: int) -> str:
    text = str(text or "")
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    keep = max(0, max_chars - 80)
    return text[:keep] + f"\n...[TRUNCATED {len(text) - keep} CHARS]..."


def make_code_feedback_config(
    raw_cfg: Optional[Dict[str, Any]],
    dataset_name: Optional[str] = None,
) -> Dict[str, Any]:
    raw_cfg = dict(raw_cfg or {})
    dataset_name = str(dataset_name or "").strip()
    datasets = _as_list(raw_cfg.get("datasets", []))
    allowed_names = {x.lower() for x in datasets} if datasets else set(CODE_FEEDBACK_DATASETS)
    dataset_allowed = bool(dataset_name) and dataset_name.lower() in allowed_names

    return {
        "enabled": _as_bool(raw_cfg.get("enabled", False)) and dataset_allowed,
        "requested_enabled": _as_bool(raw_cfg.get("enabled", False)),
        "dataset_name": dataset_name,
        "datasets": datasets,
        "timeout": int(raw_cfg.get("timeout", 15)),
        "max_candidates_per_role": int(raw_cfg.get("max_candidates_per_role", 1)),
        "max_code_chars": int(raw_cfg.get("max_code_chars", 12000)),
        "max_feedback_chars": int(raw_cfg.get("max_feedback_chars", 2000)),
    }


def is_code_feedback_enabled(cfg: Optional[Dict[str, Any]]) -> bool:
    return _as_bool((cfg or {}).get("enabled", False))


def _contains_entry_point(code: str, entry_point: str) -> bool:
    entry_point = str(entry_point or "").strip()
    if not entry_point:
        return False
    pattern = r"(^|\n)\s*def\s+" + re.escape(entry_point) + r"\s*\("
    return bool(re.search(pattern, str(code or ""), flags=re.MULTILINE))


def _extract_candidate_code_blocks(
    text: str,
    entry_point: str,
    benchmark: Any,
    max_code_chars: int,
) -> List[str]:
    candidates: List[str] = []

    for match in _CODE_BLOCK_RE.finditer(str(text or "")):
        raw_code = str(match.group("code") or "").strip()
        if not raw_code:
            continue

        parsed_code = raw_code
        if hasattr(benchmark, "parse_prediction"):
            try:
                parsed_code = str(benchmark.parse_prediction(raw_code) or "").strip()
            except Exception:
                parsed_code = raw_code

        if hasattr(benchmark, "accept_code_feedback_candidate"):
            try:
                if benchmark.accept_code_feedback_candidate(parsed_code, entry_point):
                    candidates.append(_truncate(parsed_code, max_code_chars))
                continue
            except Exception:
                pass

        if not _contains_entry_point(parsed_code, entry_point):
            continue

        candidates.append(_truncate(parsed_code, max_code_chars))

    return candidates


def _get_public_tests(
    benchmark: Any,
    gold_answer: Any,
    entry_point: str,
) -> Tuple[List[str], List[str]]:
    if not isinstance(gold_answer, dict):
        return [], []

    public_tests = list(gold_answer.get("public_tests", []) or [])
    public_imports = list(gold_answer.get("public_test_imports", []) or [])

    if public_tests:
        return public_tests, public_imports

    if hasattr(benchmark, "get_public_tests_by_task_id"):
        task_id = str(gold_answer.get("task_id", gold_answer.get("id", "")) or "")
        try:
            loaded = benchmark.get_public_tests_by_task_id(
                task_id=task_id,
                entry_point=entry_point,
            )
            if isinstance(loaded, tuple):
                tests, imports = loaded
                return list(tests or []), list(imports or [])
            return list(loaded or []), []
        except Exception:
            return [], []

    return [], []


def _run_candidate_tests(
    candidate_code: str,
    task_text: str,
    benchmark: Any,
    gold_answer: Any,
    timeout: int,
) -> Dict[str, Any]:
    if not isinstance(gold_answer, dict):
        return {
            "ran": False,
            "passed": False,
            "test_source": "none",
            "num_tests": 0,
            "feedback": "Gold metadata is unavailable; code feedback was skipped.",
        }

    entry_point = str(gold_answer.get("entry_point", "") or "").strip()
    if not entry_point:
        return {
            "ran": False,
            "passed": False,
            "test_source": "none",
            "num_tests": 0,
            "feedback": "Entry point is unavailable; code feedback was skipped.",
        }

    public_tests, public_imports = _get_public_tests(
        benchmark=benchmark,
        gold_answer=gold_answer,
        entry_point=entry_point,
    )

    if public_tests and hasattr(benchmark, "run_public_tests"):
        ok, feedback = benchmark.run_public_tests(
            solution=candidate_code,
            task_text=task_text,
            entry_point=entry_point,
            public_tests=public_tests,
            public_test_imports=public_imports,
            timeout=timeout,
        )
        return {
            "ran": True,
            "passed": bool(ok),
            "test_source": "public",
            "num_tests": len(public_tests),
            "feedback": str(feedback or ""),
        }

    if hasattr(benchmark, "run_visible_tests"):
        ok, feedback = benchmark.run_visible_tests(
            solution=candidate_code,
            task_text=task_text,
            entry_point=entry_point,
        )
        return {
            "ran": True,
            "passed": bool(ok),
            "test_source": "visible",
            "num_tests": 0,
            "feedback": str(feedback or ""),
        }

    return {
        "ran": False,
        "passed": False,
        "test_source": "none",
        "num_tests": 0,
        "feedback": "Benchmark does not expose public or visible test execution.",
    }


def _format_code_feedback_result(
    result: Dict[str, Any],
    entry_point: str,
    max_feedback_chars: int,
) -> str:
    feedback = _truncate(str(result.get("feedback", "") or ""), max_feedback_chars)
    return (
        "[Worker Code Test Feedback]\n"
        f"entry_point: {entry_point}\n"
        f"test_source: {result.get('test_source', '')}\n"
        f"num_tests: {result.get('num_tests', 0)}\n"
        f"passed: {bool(result.get('passed', False))}\n"
        "feedback:\n"
        f"{feedback if feedback else '<empty>'}"
    ).strip()


def postprocess_worker_code_feedback(
    layer_outputs: List[Dict[str, Any]],
    benchmark: Any,
    gold_answer: Any,
    task_text: str,
    feedback_cfg: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not layer_outputs or not is_code_feedback_enabled(feedback_cfg):
        return layer_outputs

    if not isinstance(gold_answer, dict):
        return layer_outputs

    entry_point = str(gold_answer.get("entry_point", "") or "").strip()
    if not entry_point:
        return layer_outputs

    max_candidates = max(1, int((feedback_cfg or {}).get("max_candidates_per_role", 1)))
    max_code_chars = int((feedback_cfg or {}).get("max_code_chars", 12000))
    max_feedback_chars = int((feedback_cfg or {}).get("max_feedback_chars", 2000))
    timeout = int((feedback_cfg or {}).get("timeout", 15))

    for item in layer_outputs:
        output = str(item.get("output", "") or "")
        candidates = _extract_candidate_code_blocks(
            text=output,
            entry_point=entry_point,
            benchmark=benchmark,
            max_code_chars=max_code_chars,
        )[:max_candidates]

        item_meta = {
            "enabled": True,
            "num_candidate_blocks": len(candidates),
            "test_calls": [],
        }

        if not candidates:
            item["code_feedback"] = item_meta
            continue

        appended_results = []
        for candidate_code in candidates:
            result = _run_candidate_tests(
                candidate_code=candidate_code,
                task_text=task_text,
                benchmark=benchmark,
                gold_answer=gold_answer,
                timeout=timeout,
            )
            item_meta["test_calls"].append(result)
            if result.get("ran"):
                appended_results.append(
                    _format_code_feedback_result(
                        result=result,
                        entry_point=entry_point,
                        max_feedback_chars=max_feedback_chars,
                    )
                )

        item_meta["num_test_calls"] = len(item_meta["test_calls"])
        item["code_feedback"] = item_meta

        if appended_results:
            item["output"] = (
                output.strip()
                + "\n\n"
                + "\n\n".join(appended_results)
            ).strip()

    return layer_outputs
