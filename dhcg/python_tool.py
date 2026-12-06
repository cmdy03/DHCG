#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import re
import sys
import time
import tempfile
import subprocess
from typing import Any, Dict, List, Optional, Tuple


WRAPPER_TAGS = ("PYTHON",)

_WRAPPER_RE = re.compile(
    r"<(?P<tag>PYTHON)(?P<attrs>[^>]*)>"
    r"(?P<body>.*?)"
    r"</(?P=tag)>",
    flags=re.IGNORECASE | re.DOTALL,
)
_PYTHON_FENCE_RE = re.compile(
    r"```(?:python|py)\s*\n(?P<code>.*?)```",
    flags=re.IGNORECASE | re.DOTALL,
)
_ATTR_RE = re.compile(
    r"(?P<key>[A-Za-z_][A-Za-z0-9_\-]*)\s*=\s*"
    r"(?:\"(?P<double>[^\"]*)\"|'(?P<single>[^']*)')"
)
_PYTHON_REQUEST_RE = re.compile(
    r"(?<![A-Za-z0-9])python(?![A-Za-z0-9])|python[_-]?assisted|python[_-]?execution",
    flags=re.IGNORECASE,
)
_PYTHON_NEGATION_RE = re.compile(
    r"\b(?:do\s+not|don't|without|no)\s+(?:use\s+)?python\b",
    flags=re.IGNORECASE,
)

CODE_DATASET_NAMES = {
    "humaneval",
    "mbpp",
    "bigcodebench",
    "apps",
    "taco",
    "codecontests",
    "codeforces-cots",
    "codeforces_cots",
    "code",
    "kodcode",
}

GENERAL_PYTHON_WORKER_PROTOCOL = (
    "\n\n[Python Execution Protocol]\n"
    "This role has Python execution enabled. If you use Python, output one complete "
    "runnable script in an ordinary Markdown ```python code block. Print concise "
    "results or use asserts for execution-relevant checks. The Python code block will be executed."
)

CODE_PYTHON_WORKER_PROTOCOL = (
    "\n\n[Python Execution Protocol]\n"
    "This role has Python execution enabled for a programming task. If you use Python "
    "to verify candidate code, output one complete runnable script in an ordinary "
    "Markdown ```python code block. Include the candidate implementation and any visible "
    "examples or self-created sanity tests in the same script, then print whether the "
    "checks passed or let asserts fail. The Python code block will be executed."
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


def _make_subprocess_env() -> Dict[str, str]:
    env = dict(os.environ)

    for key in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ]:
        env.pop(key, None)

    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    return env


def merge_python_tool_config(
    global_cfg: Optional[Dict[str, Any]],
    worker_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}

    if isinstance(global_cfg, dict):
        merged.update(global_cfg)

    worker_tool_cfg = {}
    if isinstance(worker_cfg, dict):
        worker_tool_cfg = worker_cfg.get("python_tool", {}) or {}

    if isinstance(worker_tool_cfg, dict):
        merged.update(worker_tool_cfg)

    return merged


def make_python_tool_config(
    raw_cfg: Optional[Dict[str, Any]],
    dataset_name: Optional[str] = None,
) -> Dict[str, Any]:
    raw_cfg = dict(raw_cfg or {})
    datasets = _as_list(raw_cfg.get("datasets", []))
    dataset_allowed = True

    if datasets and dataset_name:
        dataset_allowed = str(dataset_name).strip().lower() in {
            str(x).strip().lower()
            for x in datasets
        }

    if datasets and not dataset_name:
        dataset_allowed = False

    max_calls = int(raw_cfg.get("max_calls", 1))

    return {
        "enabled": _as_bool(raw_cfg.get("enabled", False)) and dataset_allowed,
        "requested_enabled": _as_bool(raw_cfg.get("enabled", False)),
        "dataset_name": dataset_name or "",
        "datasets": datasets,
        "timeout": int(raw_cfg.get("timeout", 5)),
        "max_executable_calls": int(raw_cfg.get("max_executable_calls", max_calls)),
        "max_code_chars": int(raw_cfg.get("max_code_chars", 4000)),
        "max_output_chars": int(raw_cfg.get("max_output_chars", 4000)),
        "include_code_in_result": _as_bool(raw_cfg.get("include_code_in_result", False)),
        "enable_on_code_datasets": _as_bool(raw_cfg.get("enable_on_code_datasets", False)),
    }


def is_python_tool_enabled(tool_cfg: Optional[Dict[str, Any]]) -> bool:
    return _as_bool((tool_cfg or {}).get("enabled", False))


def instruction_requests_python_tool(
    instruction_prompt: str,
    role_name: str = "",
) -> bool:
    text = f"{role_name}\n{instruction_prompt}"
    if _PYTHON_NEGATION_RE.search(text):
        return False
    return bool(_PYTHON_REQUEST_RE.search(text))


def is_code_dataset(tool_cfg: Optional[Dict[str, Any]]) -> bool:
    dataset_name = str((tool_cfg or {}).get("dataset_name", "") or "").strip().lower()
    return dataset_name in CODE_DATASET_NAMES


def get_python_worker_protocol(tool_cfg: Optional[Dict[str, Any]]) -> str:
    if is_code_dataset(tool_cfg):
        return CODE_PYTHON_WORKER_PROTOCOL
    return GENERAL_PYTHON_WORKER_PROTOCOL


def prepare_worker_python_tool_prompt(
    instruction_prompt: str,
    tool_cfg: Optional[Dict[str, Any]],
    role_name: str = "",
) -> Tuple[str, bool]:
    instruction_prompt = str(instruction_prompt or "")
    if not is_python_tool_enabled(tool_cfg):
        return instruction_prompt, False

    if is_code_dataset(tool_cfg) and not _as_bool(
        (tool_cfg or {}).get("enable_on_code_datasets", False)
    ):
        return instruction_prompt, False

    if not instruction_requests_python_tool(instruction_prompt, role_name=role_name):
        return instruction_prompt, False

    if "[Python Execution Protocol]" in instruction_prompt:
        return instruction_prompt, True

    return instruction_prompt.rstrip() + get_python_worker_protocol(tool_cfg), True


def _parse_attrs(raw_attrs: str) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    for match in _ATTR_RE.finditer(str(raw_attrs or "")):
        key = str(match.group("key") or "").strip().lower()
        value = match.group("double")
        if value is None:
            value = match.group("single")
        attrs[key] = str(value or "").strip()
    return attrs


def _extract_python_from_body(body: str) -> str:
    body = str(body or "").strip()
    match = _PYTHON_FENCE_RE.search(body)
    if match:
        return str(match.group("code") or "").strip()
    return body


def extract_wrapped_code_blocks(
    text: str,
    max_code_chars: int = 4000,
) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []

    for match in _WRAPPER_RE.finditer(str(text or "")):
        tag = str(match.group("tag") or "").strip().upper()
        body = str(match.group("body") or "")
        code = _extract_python_from_body(body)
        if not code:
            continue
        blocks.append({
            "tag": tag,
            "attrs": _parse_attrs(match.group("attrs") or ""),
            "code": _truncate(code, max_code_chars),
        })

    return blocks


def extract_markdown_python_blocks(
    text: str,
    max_code_chars: int = 4000,
) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []

    for match in _PYTHON_FENCE_RE.finditer(str(text or "")):
        code = str(match.group("code") or "").strip()
        if not code:
            continue
        blocks.append({
            "tag": "MARKDOWN_PYTHON",
            "attrs": {},
            "code": _truncate(code, max_code_chars),
        })

    return blocks


def run_python_code(
    code: str,
    timeout: int = 5,
    max_output_chars: int = 4000,
) -> Dict[str, Any]:
    started = time.time()

    try:
        with tempfile.TemporaryDirectory(prefix="dhcg_pytool_") as tmpdir:
            code_path = os.path.join(tmpdir, "tool_code.py")
            with open(code_path, "w", encoding="utf-8") as f:
                f.write(str(code or ""))

            completed = subprocess.run(
                [sys.executable, code_path],
                cwd=tmpdir,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=max(1, int(timeout)),
                env=_make_subprocess_env(),
            )

            status = "success" if completed.returncode == 0 else "error"
            return {
                "status": status,
                "returncode": int(completed.returncode),
                "stdout": _truncate(completed.stdout.strip(), max_output_chars),
                "stderr": _truncate(completed.stderr.strip(), max_output_chars),
                "elapsed_seconds": round(time.time() - started, 4),
                "timeout": False,
            }

    except subprocess.TimeoutExpired as e:
        stdout = e.stdout or ""
        stderr = e.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return {
            "status": "timeout",
            "returncode": None,
            "stdout": _truncate(str(stdout).strip(), max_output_chars),
            "stderr": _truncate(str(stderr).strip(), max_output_chars),
            "elapsed_seconds": round(time.time() - started, 4),
            "timeout": True,
        }

    except Exception as e:
        return {
            "status": "tool_error",
            "returncode": None,
            "stdout": "",
            "stderr": _truncate(repr(e), max_output_chars),
            "elapsed_seconds": round(time.time() - started, 4),
            "timeout": False,
        }


def _format_execution_result(
    header: str,
    calls: List[Dict[str, Any]],
    include_code: bool = False,
) -> str:
    if not calls:
        return ""

    parts = [header]
    for idx, call in enumerate(calls, start=1):
        result = call.get("result", {}) or {}
        parts.append(f"Call {idx}:")

        if include_code and call.get("code"):
            parts.append("code:")
            parts.append(str(call.get("code", "")).strip())

        parts.append(f"status: {result.get('status', '')}")
        parts.append(f"returncode: {result.get('returncode', '')}")
        parts.append(f"elapsed_seconds: {result.get('elapsed_seconds', '')}")

        stdout = str(result.get("stdout", "") or "").strip()
        stderr = str(result.get("stderr", "") or "").strip()
        parts.append("stdout:")
        parts.append(stdout if stdout else "<empty>")
        if stderr:
            parts.append("stderr:")
            parts.append(stderr)

        note = str(call.get("note", "") or "").strip()
        if note:
            parts.append("note:")
            parts.append(note)

    return "\n".join(parts).strip()


def postprocess_layer_tool_outputs(
    layer_outputs: List[Dict[str, Any]],
    tool_cfg: Optional[Dict[str, Any]],
    allowed_role_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    if not layer_outputs or not is_python_tool_enabled(tool_cfg):
        return layer_outputs

    timeout = int((tool_cfg or {}).get("timeout", 5))
    max_executable_calls = int((tool_cfg or {}).get("max_executable_calls", 1))
    max_code_chars = int((tool_cfg or {}).get("max_code_chars", 4000))
    max_output_chars = int((tool_cfg or {}).get("max_output_chars", 4000))
    include_code = _as_bool((tool_cfg or {}).get("include_code_in_result", False))
    allowed_role_set = None
    if allowed_role_names is not None:
        allowed_role_set = {str(x) for x in allowed_role_names}

    for idx, item in enumerate(layer_outputs):
        role_name = str(item.get("role_name", "") or "")
        if allowed_role_set is not None and role_name not in allowed_role_set:
            item["tool_execution"] = {
                "enabled": False,
                "reason": "Python execution protocol was not enabled for this role.",
                "executable_calls": [],
                "num_executable_calls": 0,
            }
            continue

        blocks = extract_markdown_python_blocks(
            item.get("output", ""),
            max_code_chars=max_code_chars,
        )
        if not blocks:
            blocks = extract_wrapped_code_blocks(
                item.get("output", ""),
                max_code_chars=max_code_chars,
            )

        item_meta = {
            "enabled": True,
            "executable_calls": [],
            "num_executable_calls": 0,
        }

        executable_blocks = blocks[:max_executable_calls]

        executable_calls = []
        for block in executable_blocks:
            executable_calls.append({
                "code": block["code"],
                "result": run_python_code(
                    code=block["code"],
                    timeout=timeout,
                    max_output_chars=max_output_chars,
                ),
            })

        if executable_calls:
            result_text = _format_execution_result(
                "[Python Execution Results]",
                executable_calls,
                include_code=include_code,
            )
            item["output"] = (str(item.get("output", "")).strip() + "\n\n" + result_text).strip()
            item_meta["executable_calls"] = executable_calls
            item_meta["num_executable_calls"] = len(executable_calls)

        item["tool_execution"] = item_meta

    return layer_outputs
