# -*- coding: utf-8 -*-

import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from dhcg.benchmarks.apps_humaneval_like import AppsHumanEvalLikeBenchmark


class KodCodeBenchmark(AppsHumanEvalLikeBenchmark):
    def parse_prediction(self, raw_output: str) -> str:
        text = str(raw_output or "").strip()
        if not text:
            return ""

        blocks = re.findall(
            r"```(?:python|py)?\s*(.*?)```",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if blocks:
            text = blocks[-1].strip()

        answer_match = re.search(
            r"\[ANSWER\]\s*:\s*(.*)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if answer_match:
            text = answer_match.group(1).strip()

        return text

    def _candidate_public_test_paths(self, name: str, file_path: str) -> List[str]:
        candidates = super()._candidate_public_test_paths(name=name, file_path=file_path)
        base_dir = file_path if file_path and os.path.isdir(file_path) else (
            os.path.dirname(file_path) if file_path else "data"
        )
        extra: List[str] = []
        if file_path and not os.path.isdir(file_path):
            stem = os.path.splitext(os.path.basename(file_path))[0]
            if stem.endswith("_validate"):
                extra.append(os.path.join(base_dir or "data", f"{stem[:-len('_validate')]}_public_test.jsonl"))
            extra.append(os.path.join(base_dir or "data", f"{stem}_public_test.jsonl"))

        extra.extend([
            os.path.join(base_dir or "data", "kodcode_public_test.jsonl"),
            os.path.join(base_dir or "data", "KodCode_public_test.jsonl"),
            "data/kodcode_public_test.jsonl",
            "data/KodCode_public_test.jsonl",
        ])

        out: List[str] = []
        seen = set()
        for path in extra + candidates:
            norm = os.path.abspath(path)
            if norm in seen:
                continue
            seen.add(norm)
            out.append(path)
        return out

    def get_gold_answer(self, problem: Dict[str, Any]) -> Dict[str, Any]:
        task_id = self.get_problem_id(problem)
        entry_point = str(problem.get("entry_point", "") or "")
        public_tests = self.get_public_tests_by_task_id(task_id, entry_point)
        if not public_tests:
            raw_public_tests = problem.get("public_tests", [])
            if isinstance(raw_public_tests, str):
                public_tests = [raw_public_tests] if raw_public_tests.strip() else []
            else:
                public_tests = [
                    str(item).strip()
                    for item in (raw_public_tests or [])
                    if str(item).strip()
                ]
        return {
            "task_id": task_id,
            "entry_point": entry_point,
            "test": problem.get("test", ""),
            "prompt": problem.get("prompt", ""),
            "public_tests": public_tests,
            "public_test_file": self.public_test_file,
        }

    def _pytest_stub(self) -> str:
        return r'''
import math


class _Raises:
    def __init__(self, expected):
        self.expected = expected

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            raise AssertionError(f"Expected exception {self.expected!r} was not raised")
        return issubclass(exc_type, self.expected)


def raises(expected):
    return _Raises(expected)


class _Approx:
    def __init__(self, expected, rel=1e-6, abs=None, nan_ok=False):
        self.expected = expected
        self.rel = rel
        self.abs = 1e-12 if abs is None else abs
        self.nan_ok = nan_ok

    def _compare_number(self, actual, expected):
        try:
            actual_f = float(actual)
            expected_f = float(expected)
        except Exception:
            return actual == expected
        if self.nan_ok and math.isnan(actual_f) and math.isnan(expected_f):
            return True
        tolerance = max(self.abs, self.rel * abs(expected_f))
        return abs(actual_f - expected_f) <= tolerance

    def _compare(self, actual, expected):
        if isinstance(expected, (list, tuple)):
            if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
                return False
            return all(self._compare(a, e) for a, e in zip(actual, expected))
        return self._compare_number(actual, expected)

    def __eq__(self, actual):
        return self._compare(actual, self.expected)

    def __repr__(self):
        return f"approx({self.expected!r})"


def approx(expected, rel=1e-6, abs=None, nan_ok=False):
    return _Approx(expected, rel=rel, abs=abs, nan_ok=nan_ok)


def fixture(*args, **kwargs):
    if args and callable(args[0]) and len(args) == 1 and not kwargs:
        args[0].__kodcode_fixture__ = True
        return args[0]

    def decorator(fn):
        fn.__kodcode_fixture__ = True
        return fn

    return decorator


def main(*args, **kwargs):
    return 0


class _Mark:
    def parametrize(self, argnames, argvalues):
        def decorator(fn):
            fn.__kodcode_parametrize__ = (argnames, argvalues)
            return fn
        return decorator


mark = _Mark()
'''

    def _runner_code(self) -> str:
        return r'''
import importlib.util
import inspect
import json
import os
import pathlib
import sys
import tempfile
import traceback


def _load_module(name, path, injected=None):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if injected:
        module.__dict__.update(injected)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _parametrize_cases(fn):
    marker = getattr(fn, "__kodcode_parametrize__", None)
    if not marker:
        return None
    argnames, argvalues = marker
    if isinstance(argnames, str):
        names = [part.strip() for part in argnames.split(",") if part.strip()]
    else:
        names = list(argnames)
    cases = []
    for raw in argvalues:
        if len(names) == 1:
            values = [raw]
        elif isinstance(raw, (list, tuple)):
            values = list(raw)
        else:
            values = [raw]
        cases.append(dict(zip(names, values)))
    return cases


def _required_parameters(fn):
    signature = inspect.signature(fn)
    return [
        p for p in signature.parameters.values()
        if p.default is inspect._empty
        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    ]


class _MonkeyPatch:
    def __init__(self):
        self._undo = []

    def setattr(self, target, name=None, value=None, raising=True):
        if isinstance(target, str):
            module_name, attr_name = target.rsplit(".", 1)
            module = __import__(module_name, fromlist=[attr_name])
            obj = module
            attr = attr_name
            new_value = name
        else:
            obj = target
            attr = name
            new_value = value
        existed = hasattr(obj, attr)
        old_value = getattr(obj, attr, None)
        if not existed and raising:
            raise AttributeError(attr)
        self._undo.append(("attr", obj, attr, existed, old_value))
        setattr(obj, attr, new_value)

    def setitem(self, mapping, name, value):
        existed = name in mapping
        old_value = mapping.get(name)
        self._undo.append(("item", mapping, name, existed, old_value))
        mapping[name] = value

    def setenv(self, name, value):
        self.setitem(os.environ, name, str(value))

    def delenv(self, name, raising=True):
        if name not in os.environ:
            if raising:
                raise KeyError(name)
            return
        old_value = os.environ.get(name)
        self._undo.append(("item", os.environ, name, True, old_value))
        del os.environ[name]

    def undo(self):
        for kind, obj, name, existed, old_value in reversed(self._undo):
            if kind == "attr":
                if existed:
                    setattr(obj, name, old_value)
                elif hasattr(obj, name):
                    delattr(obj, name)
            else:
                if existed:
                    obj[name] = old_value
                elif name in obj:
                    del obj[name]
        self._undo.clear()


def _fixture_kwargs(module, required, existing=None):
    existing = dict(existing or {})
    kwargs = dict(existing)
    for param in required:
        if param.name in kwargs:
            continue
        if param.name == "tmp_path":
            kwargs[param.name] = pathlib.Path(tempfile.mkdtemp(prefix="kodcode_tmp_path_"))
            continue
        if param.name == "tmpdir":
            kwargs[param.name] = pathlib.Path(tempfile.mkdtemp(prefix="kodcode_tmpdir_"))
            continue
        if param.name == "monkeypatch":
            kwargs[param.name] = _MonkeyPatch()
            continue
        provider = getattr(module, param.name, None)
        if not callable(provider):
            raise TypeError(f"Cannot call test requiring fixture {param.name!r}; no provider found")
        provider_required = _required_parameters(provider)
        if provider_required:
            raise TypeError(f"Fixture provider {param.name!r} requires unsupported arguments")
        kwargs[param.name] = provider()
    return kwargs


def _cleanup_fixtures(kwargs):
    for value in kwargs.values():
        undo = getattr(value, "undo", None)
        if callable(undo):
            undo()


def main():
    payload_path = sys.argv[1]
    with open(payload_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    workdir = payload["workdir"]
    sys.path.insert(0, workdir)

    try:
        solution_module = _load_module("solution", os.path.join(workdir, "solution.py"))
        injected = {
            key: value
            for key, value in vars(solution_module).items()
            if not key.startswith("_")
        }
        module = _load_module(
            "test_candidate",
            os.path.join(workdir, "test_candidate.py"),
            injected=injected,
        )
        executed = 0
        for name, obj in sorted(vars(module).items()):
            if not name.startswith("test_") or not callable(obj):
                continue
            cases = _parametrize_cases(obj)
            if cases is not None:
                for kwargs in cases:
                    required = _required_parameters(obj)
                    call_kwargs = _fixture_kwargs(module, required, existing=kwargs)
                    try:
                        obj(**call_kwargs)
                    finally:
                        _cleanup_fixtures(call_kwargs)
                    executed += 1
                continue
            required = _required_parameters(obj)
            if required:
                call_kwargs = _fixture_kwargs(module, required)
                try:
                    obj(**call_kwargs)
                finally:
                    _cleanup_fixtures(call_kwargs)
            else:
                obj()
            executed += 1
        print(json.dumps({"status": "PASS", "message": f"Executed {executed} KodCode tests."}))
    except Exception as exc:
        print(json.dumps({
            "status": "FAIL",
            "message": f"Error: {exc}\nTraceback:\n{traceback.format_exc()[-4000:]}",
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
'''

    def _run_kodcode_tests(
        self,
        solution: str,
        test_code: str,
        timeout: int,
    ) -> Tuple[bool, str]:
        solution = self.parse_prediction(solution)
        if not solution.strip():
            return False, "No executable Python code was found."
        if not str(test_code or "").strip():
            return False, "No KodCode tests were provided."

        with tempfile.TemporaryDirectory(prefix="kodcode_eval_") as tmpdir:
            solution_path = os.path.join(tmpdir, "solution.py")
            test_path = os.path.join(tmpdir, "test_candidate.py")
            pytest_path = os.path.join(tmpdir, "pytest.py")
            runner_path = os.path.join(tmpdir, "runner.py")
            payload_path = os.path.join(tmpdir, "payload.json")

            with open(solution_path, "w", encoding="utf-8") as f:
                f.write(solution)
                f.write("\n")
            with open(test_path, "w", encoding="utf-8") as f:
                f.write(str(test_code or ""))
                f.write("\n")
            with open(pytest_path, "w", encoding="utf-8") as f:
                f.write(self._pytest_stub())
            with open(runner_path, "w", encoding="utf-8") as f:
                f.write(self._runner_code())
            with open(payload_path, "w", encoding="utf-8") as f:
                json.dump({"workdir": tmpdir}, f)

            try:
                completed = subprocess.run(
                    [sys.executable, runner_path, payload_path],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=max(int(timeout), 1),
                    env=self._make_subprocess_env(),
                )
            except subprocess.TimeoutExpired:
                return False, "Execution timed out on KodCode tests."

            if completed.returncode != 0:
                return (
                    False,
                    "KodCode runner exited with non-zero status.\n"
                    f"returncode={completed.returncode}\n"
                    f"stdout:\n{completed.stdout[-3000:]}\n"
                    f"stderr:\n{completed.stderr[-3000:]}",
                )

            try:
                result = json.loads(completed.stdout.strip().splitlines()[-1])
            except Exception:
                return (
                    False,
                    "KodCode runner returned non-JSON output.\n"
                    f"stdout:\n{completed.stdout[-3000:]}\n"
                    f"stderr:\n{completed.stderr[-3000:]}",
                )

            return result.get("status") == self.PASS, str(result.get("message", ""))

    def run_public_tests(
        self,
        solution: str,
        task_text: str,
        entry_point: str,
        public_tests: Optional[List[str]] = None,
        public_test_imports: Optional[List[str]] = None,
        timeout: int = 15,
    ) -> Tuple[bool, str]:
        tests = [str(x).strip() for x in (public_tests or []) if str(x).strip()]
        if not tests:
            tests = self.get_public_tests_by_task_id("", entry_point)
        if not tests:
            return True, "No KodCode public tests found."

        ok, message = self._run_kodcode_tests(
            solution=solution,
            test_code="\n\n".join(tests),
            timeout=timeout,
        )
        if ok:
            return True, f"Syntax and {len(tests)} KodCode public test snippets passed."
        return False, message

    def is_correct(self, prediction: Any, gold_answer: Any) -> bool:
        if not isinstance(gold_answer, dict):
            return False
        ok, _ = self._run_kodcode_tests(
            solution=str(prediction or ""),
            test_code=str(gold_answer.get("test", "") or ""),
            timeout=45,
        )
        return bool(ok)
