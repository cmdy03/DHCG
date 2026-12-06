# -*- coding: utf-8 -*-

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

from dhcg.benchmarks.benchmark import BaseBenchmark
from dhcg.benchmarks.generator_prompts import (
    build_python_code_generator_prompt,
    extract_python_code_with_leading_context,
)


logger = logging.getLogger(__name__)


class AppsHumanEvalLikeBenchmark(BaseBenchmark):
    def __init__(self, name: str, file_path: str, log_path: str):
        super().__init__(name, file_path, log_path)
        self.public_test_map: Dict[str, Dict[str, Any]] = {}
        self.public_test_file = ""
        self._try_load_default_public_tests(name=name, file_path=file_path)

    def get_problem_id(self, problem: Dict[str, Any]) -> str:
        return str(problem.get("task_id", problem.get("id", "")))

    def get_input_text(self, problem: Dict[str, Any]):
        return problem

    def get_graph_input_text(self, problem: Dict[str, Any]) -> str:
        return self.get_task_text(problem)

    def get_task_text(self, problem: Dict[str, Any]) -> str:
        return str(problem.get("prompt", "") or "")

    def get_gold_answer(self, problem: Dict[str, Any]) -> Dict[str, Any]:
        task_id = self.get_problem_id(problem)
        entry_point = str(problem.get("entry_point", "") or "")
        return {
            "task_id": task_id,
            "entry_point": entry_point,
            "test": problem.get("test", ""),
            "prompt": problem.get("prompt", ""),
            "public_tests": self.get_public_tests_by_task_id(task_id, entry_point),
            "public_test_file": self.public_test_file,
        }

    def _candidate_public_test_paths(self, name: str, file_path: str) -> List[str]:
        candidates: List[str] = []
        file_path = str(file_path or "").strip()
        name = str(name or "apps_humaneval_like").strip()

        if file_path:
            base_dir = file_path if os.path.isdir(file_path) else os.path.dirname(file_path)
            if base_dir:
                candidates.extend([
                    os.path.join(base_dir, f"{name}_public_test.jsonl"),
                    os.path.join(base_dir, f"{name.lower()}_public_test.jsonl"),
                    os.path.join(base_dir, "apps_humaneval_like_public_test.jsonl"),
                    os.path.join(base_dir, "apps_humaneval_like_public_tests.jsonl"),
                ])

        candidates.extend([
            "data/apps_humaneval_like_public_test.jsonl",
            "data/apps_humaneval_like_public_tests.jsonl",
        ])

        out: List[str] = []
        seen = set()
        for path in candidates:
            norm = os.path.abspath(path)
            if norm not in seen:
                seen.add(norm)
                out.append(path)
        return out

    def load_public_tests(self, public_test_file: str) -> None:
        public_test_file = str(public_test_file or "").strip()
        if not public_test_file or not os.path.exists(public_test_file):
            return

        loaded = 0
        with open(public_test_file, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue

                task_id = str(
                    obj.get("task_id", obj.get("problem_id", obj.get("id", ""))) or ""
                ).strip()
                entry_point = str(obj.get("entry_point", "") or "").strip()
                tests = obj.get("test", obj.get("tests", obj.get("public_tests", [])))
                if isinstance(tests, str):
                    tests = [tests]
                tests = [str(x).strip() for x in (tests or []) if str(x).strip()]
                if not tests:
                    continue

                item = {
                    "tests": tests,
                    "task_id": task_id,
                    "entry_point": entry_point,
                    "line_idx": line_idx,
                }

                indexed = False
                if task_id:
                    self.public_test_map[f"task_id::{task_id}"] = item
                    indexed = True
                if entry_point:
                    self.public_test_map[f"entry_point::{entry_point}"] = item
                    indexed = True
                self.public_test_map[f"line::{line_idx}"] = item
                if indexed:
                    loaded += 1

        if loaded:
            self.public_test_file = public_test_file
            logger.info("Loaded APPS HumanEval-like public tests: %s from %s", loaded, public_test_file)

    def _try_load_default_public_tests(self, name: str, file_path: str) -> None:
        for path in self._candidate_public_test_paths(name=name, file_path=file_path):
            if os.path.exists(path):
                self.load_public_tests(path)
                if self.public_test_map:
                    return

    def get_public_tests_by_task_id(self, task_id: Any, entry_point: Any = "") -> List[str]:
        task_id = str(task_id or "").strip()
        entry_point = str(entry_point or "").strip()
        item: Dict[str, Any] = {}
        if task_id:
            item = self.public_test_map.get(f"task_id::{task_id}", {})
        if not item and entry_point:
            item = self.public_test_map.get(f"entry_point::{entry_point}", {})
        return list(item.get("tests", []) or [])

    def build_generator_prompt(
        self,
        task_text: str,
        final_layer_outputs: List[Dict[str, Any]],
    ) -> str:
        return build_python_code_generator_prompt(task_text, final_layer_outputs)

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

        return extract_python_code_with_leading_context(text)

    def repair_prediction(self, raw_output: str, task_text: str = "") -> str:
        return self.parse_prediction(raw_output)

    def extract_answer(self, raw_output: str, task_text: str = "") -> str:
        return self.parse_prediction(raw_output)

    def postprocess_answer(self, raw_output: str) -> str:
        return self.parse_prediction(raw_output)

    def _make_subprocess_env(self) -> Dict[str, str]:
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
        return env

    def _run_python_payload(self, payload: Dict[str, Any], timeout: int) -> Dict[str, Any]:
        runner_code = r'''
import ast
import collections
import contextlib
import inspect
import io
import json
import sys
import traceback
from typing import Any, Dict, List, Optional, Tuple

def build_exec_env():
    return {
        "__builtins__": __builtins__,
        "math": __import__("math"),
        "hashlib": __import__("hashlib"),
        "re": __import__("re"),
        "itertools": __import__("itertools"),
        "functools": __import__("functools"),
        "collections": collections,
        "heapq": __import__("heapq"),
        "bisect": __import__("bisect"),
        "json": __import__("json"),
        "Counter": collections.Counter,
        "defaultdict": collections.defaultdict,
        "deque": collections.deque,
        "List": List,
        "Dict": Dict,
        "Tuple": Tuple,
        "Optional": Optional,
        "Any": Any,
    }

def short_repr(value, limit=600):
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def run_check_function(check_func, entry_func):
    try:
        sig = inspect.signature(check_func)
        if len(sig.parameters) >= 1:
            return check_func(entry_func)
        return check_func()
    except (TypeError, ValueError):
        try:
            return check_func(entry_func)
        except TypeError:
            return check_func()


def dhcg_equal(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(left, float) or isinstance(right, float):
            return abs(left - right) <= max(1e-12, 1e-12 * max(abs(left), abs(right)))
        return left == right
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(dhcg_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(dhcg_equal(left[key], right[key]) for key in left)
    return left == right


class DHCGEqualityTransformer(ast.NodeTransformer):
    def visit_Compare(self, node):
        self.generic_visit(node)
        if (
            len(node.ops) == 1
            and len(node.comparators) == 1
            and isinstance(node.ops[0], ast.Eq)
        ):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="__dhcg_equal", ctx=ast.Load()),
                    args=[node.left, node.comparators[0]],
                    keywords=[],
                ),
                node,
            )
        return node


def compile_test_block(test_block, entry_point):
    tree = ast.parse(test_block)
    harness_name = "check"
    if entry_point == "check":
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "check":
                node.name = "__dhcg_test_check"
                harness_name = node.name
                break
    tree = DHCGEqualityTransformer().visit(tree)
    ast.fix_missing_locations(tree)
    return compile(tree, "<apps_humaneval_like_test>", "exec"), harness_name


def run_single_assert(test_block, global_dict):
    tree = ast.parse(test_block)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return False

    condition = tree.body[0].test
    if (
        isinstance(condition, ast.Compare)
        and len(condition.ops) == 1
        and len(condition.comparators) == 1
        and isinstance(condition.ops[0], ast.Eq)
    ):
        got = eval(compile(ast.Expression(condition.left), "<public_assert>", "eval"), global_dict)
        expected = eval(
            compile(ast.Expression(condition.comparators[0]), "<public_assert>", "eval"),
            global_dict,
        )
        if not dhcg_equal(got, expected):
            raise AssertionError(f"expected {short_repr(expected)}, got {short_repr(got)}")
        return True

    passed = eval(compile(ast.Expression(condition), "<public_assert>", "eval"), global_dict)
    if not passed:
        raise AssertionError(f"condition evaluated to False: {test_block}")
    return True


def run_public_test(test_block, global_dict, entry_point):
    test_block = str(test_block or "").strip()
    if not test_block:
        return

    if entry_point in global_dict and callable(global_dict[entry_point]):
        global_dict["candidate"] = global_dict[entry_point]
    global_dict["__dhcg_equal"] = dhcg_equal

    if run_single_assert(test_block, global_dict):
        return

    compiled_test, harness_name = compile_test_block(test_block, entry_point)
    before_check = global_dict.get(harness_name, None)
    exec(compiled_test, global_dict)
    check_func = global_dict.get(harness_name, None)
    if check_func is not None and check_func is not before_check and callable(check_func):
        run_check_function(check_func, global_dict[entry_point])

def main():
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        payload = json.load(f)

    solution = payload.get("solution", "") or ""
    entry_point = payload.get("entry_point", "") or ""
    test = payload.get("test", "") or ""
    public_tests = payload.get("public_tests", []) or []
    mode = payload.get("mode", "judge")
    captured = io.StringIO()

    try:
        global_dict = build_exec_env()
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            exec(solution, global_dict)
            if entry_point not in global_dict:
                raise ValueError(f"Function {entry_point} is not defined in the solution.")
            global_dict["candidate"] = global_dict[entry_point]

            if mode == "public":
                for public_test in public_tests:
                    run_public_test(public_test, global_dict, entry_point)
            else:
                exec(test, global_dict)
                if "check" not in global_dict:
                    raise ValueError("Test code does not define check(candidate).")
                global_dict["check"](global_dict["candidate"])

        print(json.dumps({"status": "PASS", "message": "Tests passed."}, ensure_ascii=False))
    except Exception as e:
        print(json.dumps({
            "status": "FAIL",
            "message": f"Error: {e}\nTraceback:\n{traceback.format_exc()}\nCaptured output:\n{captured.getvalue()[-2000:]}",
        }, ensure_ascii=False))

if __name__ == "__main__":
    main()
'''
        payload_path = ""
        runner_path = ""
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as f:
                json.dump(payload, f, ensure_ascii=False)
                payload_path = f.name
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".py", delete=False) as f:
                f.write(runner_code)
                runner_path = f.name

            completed = subprocess.run(
                [sys.executable, runner_path, payload_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=max(int(timeout), 1),
                env=self._make_subprocess_env(),
            )
            if completed.returncode != 0:
                return {
                    "status": "FAIL",
                    "message": (
                        f"Runner exited with status {completed.returncode}.\n"
                        f"stdout:\n{completed.stdout[-3000:]}\n"
                        f"stderr:\n{completed.stderr[-3000:]}"
                    ),
                }
            return json.loads(completed.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            return {"status": "FAIL", "message": "Execution timed out."}
        except Exception as e:
            return {"status": "FAIL", "message": f"Evaluation error: {repr(e)}\n{traceback.format_exc()}"}
        finally:
            for path in [payload_path, runner_path]:
                if path:
                    try:
                        os.remove(path)
                    except Exception:
                        pass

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
            return True, "No public tests found."

        result = self._run_python_payload(
            {
                "mode": "public",
                "solution": self.parse_prediction(solution),
                "entry_point": entry_point,
                "public_tests": tests,
            },
            timeout=timeout,
        )
        return result.get("status") == self.PASS, str(result.get("message", ""))

    def is_correct(self, prediction: Any, gold_answer: Any) -> bool:
        if not isinstance(gold_answer, dict):
            return False
        entry_point = str(gold_answer.get("entry_point", "") or "")
        test = str(gold_answer.get("test", "") or "")
        if not entry_point or not test:
            return False

        result = self._run_python_payload(
            {
                "mode": "judge",
                "solution": self.parse_prediction(str(prediction or "")),
                "entry_point": entry_point,
                "test": test,
            },
            timeout=45,
        )
        return result.get("status") == self.PASS

    def calculate_score(self, expected_output: Any, prediction: Any) -> Tuple[float, Any]:
        return (1.0 if self.is_correct(prediction, expected_output) else 0.0), prediction
