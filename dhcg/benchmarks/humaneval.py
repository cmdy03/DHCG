import ast
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple


from dhcg.benchmarks.benchmark import BaseBenchmark
from dhcg.benchmarks.generator_prompts import (
    build_python_code_generator_prompt,
    extract_python_code_with_leading_context,
)
try:
    from metagpt.logs import logger
except Exception:
    logger = logging.getLogger(__name__)

try:
    from metagpt.utils.sanitize import sanitize
except Exception:
    def sanitize(code: str, entrypoint: str = "") -> str:
        return code


def _is_structurally_unchanged_python(previous_code: str, repaired_code: str) -> bool:
    """Return whether a repair changed executable Python structure, ignoring formatting."""
    previous_code = str(previous_code or "").strip()
    repaired_code = str(repaired_code or "").strip()
    if previous_code == repaired_code:
        return True

    try:
        previous_tree = ast.parse(previous_code)
        repaired_tree = ast.parse(repaired_code)
    except SyntaxError:
        return False

    return ast.dump(previous_tree, include_attributes=False) == ast.dump(
        repaired_tree,
        include_attributes=False,
    )


class HumanEvalBenchmark(BaseBenchmark):
    def __init__(self, name: str, file_path: str, log_path: str):
        super().__init__(name, file_path, log_path)
        self.public_test_map: Dict[str, Dict[str, Any]] = {}
        self.public_test_file: str = ""
        self._try_load_default_public_tests(name=name, file_path=file_path)

    class TimeoutError(Exception):
        pass

    # ============================================================
    # Interfaces for generate.py / evaluate.py
    # ============================================================

    def get_problem_id(self, problem: Dict[str, Any]) -> str:
        return str(problem.get("task_id", ""))

    def get_input_text(self, problem: Dict[str, Any]):
        return problem

    def get_graph_input_text(self, problem: Dict[str, Any]) -> str:
        return str(problem.get("prompt", ""))

    def get_task_text(self, problem: Dict[str, Any]) -> str:
        return str(problem.get("prompt", ""))

    def get_gold_answer(self, problem: Dict[str, Any]) -> Dict[str, Any]:
        """
        HumanEval is scored by executing generated code against tests.
        The gold answer is therefore a metadata dict, not a literal answer.
        """
        task_id = problem.get("task_id", "")
        entry_point = problem.get("entry_point", "")
        public_tests = self._normalize_public_tests(problem.get("public_tests", []))
        if not public_tests:
            public_tests = self.get_public_tests_by_task_id(
                task_id=task_id,
                entry_point=entry_point,
            )

        return {
            "task_id": task_id,
            "entry_point": entry_point,
            "test": problem.get("test", ""),
            "canonical_solution": problem.get("canonical_solution", ""),
            "prompt": problem.get("prompt", ""),
            "public_tests": public_tests,
            "public_test_file": self.public_test_file,
        }

    # ============================================================
    # Public test loading
    # ============================================================

    def _candidate_public_test_paths(self, name: str, file_path: str) -> List[str]:
        candidates: List[str] = []
        file_path = str(file_path or "").strip()
        name = str(name or "humaneval").strip()

        if file_path:
            base_dir = file_path if os.path.isdir(file_path) else os.path.dirname(file_path)
            if base_dir:
                candidates.extend([
                    os.path.join(base_dir, f"{name}_public_test.jsonl"),
                    os.path.join(base_dir, f"{name.lower()}_public_test.jsonl"),
                    os.path.join(base_dir, "humaneval_public_test.jsonl"),
                    os.path.join(base_dir, "HumanEval_public_test.jsonl"),
                    os.path.join(base_dir, "humaneval_public_tests.jsonl"),
                    os.path.join(base_dir, "HumanEval_public_tests.jsonl"),
                ])

        candidates.extend([
            "data/humaneval_public_test.jsonl",
            "data/HumanEval_public_test.jsonl",
            "data/humaneval_public_tests.jsonl",
            "data/HumanEval_public_tests.jsonl",
        ])

        deduped: List[str] = []
        seen = set()
        for p in candidates:
            norm = os.path.abspath(p)
            if norm not in seen:
                seen.add(norm)
                deduped.append(p)
        return deduped

    def _normalize_public_tests(self, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, (list, tuple)):
            tests = []
            for item in value:
                if isinstance(item, str) and item.strip():
                    tests.append(item.strip())
            return tests
        return []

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

                entry_point = str(obj.get("entry_point", "") or "").strip()
                task_id = str(
                    obj.get("task_id", obj.get("problem_id", obj.get("id", ""))) or ""
                ).strip()
                tests = self._normalize_public_tests(
                    obj.get("test", obj.get("tests", obj.get("public_tests", [])))
                )

                if not tests:
                    continue

                item = {
                    "tests": tests,
                    "entry_point": entry_point,
                    "task_id": task_id,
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

        if loaded > 0:
            self.public_test_file = public_test_file
            logger.info(f"Loaded HumanEval public tests: {loaded} items from {public_test_file}")

    def _try_load_default_public_tests(self, name: str, file_path: str) -> None:
        for p in self._candidate_public_test_paths(name=name, file_path=file_path):
            if os.path.exists(p):
                self.load_public_tests(p)
                if self.public_test_map:
                    return

    def get_public_tests_by_task_id(
        self,
        task_id: Any,
        entry_point: Any = "",
    ) -> List[str]:
        task_id = str(task_id or "").strip()
        entry_point = str(entry_point or "").strip()

        item = {}
        if task_id:
            item = self.public_test_map.get(f"task_id::{task_id}", {})
        if not item and entry_point:
            item = self.public_test_map.get(f"entry_point::{entry_point}", {})

        return list(item.get("tests", []) or [])

    # ============================================================
    # Generator / extraction / repair prompts
    # ============================================================

    def build_generator_prompt(
        self,
        task_text: str,
        final_layer_outputs: List[Dict[str, Any]],
    ) -> str:
        """
        Called by evaluate.py if hasattr(benchmark, "build_generator_prompt").
        For HumanEval, the final generator should produce Python code only.
        """
        return build_python_code_generator_prompt(task_text, final_layer_outputs)

    def build_extraction_prompt(self, raw_output: str, task_text: str = "") -> str:
        """
        Optional LLM-based extraction prompt.

        The current evaluate.py usually calls parse_prediction() directly.
        This prompt is useful if you later add a separate extraction model call.
        """
        return (
            "You are a code extraction module for a HumanEval programming task.\n"
            "Your job is NOT to solve the task again.\n"
            "Only extract the final Python function implementation from the model output.\n\n"

            "Task prompt:\n"
            f"{task_text}\n\n"

            "Model output:\n"
            f"{raw_output}\n\n"

            "Extraction rules:\n"
            "1. Return ONLY Python code.\n"
            "2. Keep the required function definition and its implementation.\n"
            "3. Remove markdown fences, explanations, tests, examples, and [ANSWER] tags.\n"
            "4. Do not change the algorithm unless required to remove non-code text.\n"
            "5. If no valid function implementation is present, return an empty string.\n\n"

            "Extracted Python code:"
        )

    def get_extraction_prompt(self, raw_output: str, task_text: str = "") -> str:
        """
        Interface alias.
        """
        return self.build_extraction_prompt(raw_output=raw_output, task_text=task_text)

    def build_code_repair_prompt(
        self,
        task_text: str,
        previous_code: str,
        feedback: str,
        final_layer_outputs: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """
        Optional prompt for public-visible-test repair.

        Feedback may come from the separate ``public_tests`` field or visible
        examples in the task prompt, but never from ``problem['test']``, which
        is reserved for held-out final scoring.
        """
        blocks = []
        for item in final_layer_outputs or []:
            role_name = item.get("role_name", "UnknownRole")
            output = item.get("output", "")
            blocks.append(
                f"[Role]: {role_name}\n"
                f"[Output]:\n{output}"
            )
        joined = "\n\n----------------\n\n".join(blocks)
        return (
            "You are a code repair module for a HumanEval programming task.\n"
            "Your job is to fix the Python function using the task, prior agent outputs, and visible-test feedback.\n"
            "Do NOT use or infer hidden tests.\n\n"

            "Treat a failed test as an observed defect, not optional advice: identify the failing behavior and "
            "change the relevant executable logic.\n\n"

            "Task prompt:\n"
            f"{task_text}\n\n"

            "Final-layer agent outputs:\n"
            f"{joined}\n\n"

            "Previous code:\n"
            f"{previous_code}\n\n"

            "Visible-test feedback:\n"
            f"{feedback}\n\n"

            "Repair rules:\n"
            "1. Output ONLY Python code.\n"
            "2. Preserve the required function name and signature from the task prompt.\n"
            "3. Do NOT output markdown code fences.\n"
            "4. Do NOT output explanations, tests, examples, or [ANSWER] tags.\n"
            "5. Fix the implementation so it satisfies the task and visible examples.\n"
            "6. After failed feedback, do NOT return the same or a formatting-only equivalent implementation; "
            "make the relevant behavior change.\n"
            "7. Before returning, verify that the reported failing input would now produce the expected result and "
            "that the code is syntactically complete.\n\n"

            "Return only the complete corrected Python function implementation."
        )

    # ============================================================
    # Prediction parsing
    # ============================================================

    def parse_prediction(self, raw_output: str) -> str:
        """
        Deterministically extract executable Python code from the generator output.
        This is benchmark-specific and should not be handled in evaluate.py.
        """
        text = str(raw_output or "").strip()
        if not text:
            return ""

        # Prefer fenced Python code if present.
        code_blocks = re.findall(
            r"```(?:python|py)?\s*(.*?)```",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if code_blocks:
            for block in code_blocks:
                if re.search(r"^\s*def\s+\w+\s*\(", block, flags=re.MULTILINE):
                    return block.strip()
            return code_blocks[-1].strip()

        # Remove accidental [ANSWER]: prefix.
        answer_match = re.search(
            r"\[ANSWER\]\s*:\s*(.*)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if answer_match:
            text = answer_match.group(1).strip()

        try:
            tree = ast.parse(text)
            if any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                for node in tree.body
            ):
                return text
        except SyntaxError:
            pass

        # Keep the final implementation, preserving immediately preceding imports
        # and rationale comments because they remain valid executable Python.
        return extract_python_code_with_leading_context(text)

    def repair_prediction(self, raw_output: str, task_text: str = "") -> str:
        return self.parse_prediction(raw_output)

    def extract_answer(self, raw_output: str, task_text: str = "") -> str:
        """
        Interface alias.
        """
        return self.parse_prediction(raw_output)

    def postprocess_answer(self, raw_output: str) -> str:
        """
        Interface alias.
        """
        return self.parse_prediction(raw_output)

    # ============================================================
    # Visible example testing
    # ============================================================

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

    def _run_python_payload_in_subprocess(
        self,
        runner_code: str,
        payload: Dict[str, Any],
        timeout: int,
    ) -> Dict[str, Any]:
        payload_path = ""
        runner_path = ""

        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                suffix=".json",
                delete=False,
            ) as f:
                json.dump(payload, f, ensure_ascii=False)
                payload_path = f.name

            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                suffix=".py",
                delete=False,
            ) as f:
                f.write(runner_code)
                runner_path = f.name

            completed = subprocess.run(
                [sys.executable, runner_path, payload_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                env=self._make_subprocess_env(),
            )

            if completed.returncode != 0:
                return {
                    "status": "FAIL",
                    "message": (
                        "Subprocess exited with non-zero status.\n"
                        f"returncode={completed.returncode}\n"
                        f"stderr:\n{completed.stderr[-4000:]}\n"
                        f"stdout:\n{completed.stdout[-4000:]}"
                    ),
                }

            stdout = completed.stdout.strip()
            if not stdout:
                return {
                    "status": "FAIL",
                    "message": f"Subprocess returned empty stdout. stderr:\n{completed.stderr[-4000:]}",
                }

            try:
                result_obj = json.loads(stdout.splitlines()[-1])
            except Exception:
                return {
                    "status": "FAIL",
                    "message": (
                        "Subprocess returned non-JSON output.\n"
                        f"stdout:\n{completed.stdout[-4000:]}\n"
                        f"stderr:\n{completed.stderr[-4000:]}"
                    ),
                }

            if not isinstance(result_obj, dict):
                return {
                    "status": "FAIL",
                    "message": f"Subprocess result is not a JSON object: {result_obj!r}",
                }

            return result_obj

        except subprocess.TimeoutExpired:
            return {
                "status": "FAIL",
                "message": "Execution timed out in subprocess.",
            }

        except Exception as e:
            return {
                "status": "FAIL",
                "message": f"Subprocess evaluation error: {repr(e)}\n{traceback.format_exc()}",
            }

        finally:
            for path in [payload_path, runner_path]:
                if path:
                    try:
                        os.remove(path)
                    except Exception:
                        pass

    def _build_exec_env(self) -> Dict[str, Any]:
        return {
            "__builtins__": __builtins__,
            "math": __import__("math"),
            "hashlib": __import__("hashlib"),
            "re": __import__("re"),
            "itertools": __import__("itertools"),
            "functools": __import__("functools"),
            "collections": __import__("collections"),
            "heapq": __import__("heapq"),
            "bisect": __import__("bisect"),
            "List": List,
            "Dict": Dict,
            "Tuple": Tuple,
            "Optional": Optional,
            "Any": Any,
        }

    def _add_special_helpers(self, solution: str, entry_point: str) -> str:
        if entry_point == "decode_cyclic":
            solution = (
                '\n\ndef encode_cyclic(s: str):\n'
                '    """returns encoded string by cycling groups of three characters."""\n'
                '    groups = [s[(3 * i):min((3 * i + 3), len(s))] for i in range((len(s) + 2) // 3)]\n'
                '    groups = [(group[1:] + group[0]) if len(group) == 3 else group for group in groups]\n'
                '    return "".join(groups)\n\n'
                + solution
            )
        elif entry_point == "decode_shift":
            solution = (
                '\n\ndef encode_shift(s: str):\n'
                '    """returns encoded string by shifting every character by 5 in the alphabet."""\n'
                '    return "".join([chr(((ord(ch) + 5 - ord("a")) % 26) + ord("a")) for ch in s])\n\n'
                + solution
            )
        elif entry_point == "find_zero":
            solution = (
                "\n\ndef poly(xs: list, x: float):\n"
                "    return sum(coeff * (x ** i) for i, coeff in enumerate(xs))\n\n"
                + solution
            )
        return solution

    def _extract_visible_tests(self, task_text: str) -> List[Tuple]:
        """
        Extract visible examples from the prompt only.

        Supports:
        1. assert foo(...) == ...
        2. doctest style:
           >>> foo(...)
           expected
        """
        visible_tests: List[Tuple] = []
        text = str(task_text or "")

        # Simple assert lines.
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("assert "):
                visible_tests.append(("assert", s))

        # Doctest-style examples.
        lines = text.splitlines()
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if not line.startswith(">>>"):
                i += 1
                continue

            expr = line[3:].strip()
            expected = None
            j = i + 1
            while j < len(lines):
                nxt = lines[j].strip()
                if not nxt:
                    j += 1
                    continue
                if nxt.startswith(">>>"):
                    break
                if nxt.startswith(chr(34) * 3) or nxt.startswith(chr(39) * 3):
                    break
                expected = nxt
                break

            if expr and expected is not None:
                visible_tests.append(("doctest", expr, expected))

            i = max(j, i + 1)

        return visible_tests

    def _run_visible_tests_subprocess(
        self,
        prepared_solution: str,
        visible_tests: List[Tuple],
        entry_point: str,
        timeout: int = 25,
    ) -> Tuple[bool, str]:
        runner_code = r'''
import ast
import contextlib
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
        "collections": __import__("collections"),
        "heapq": __import__("heapq"),
        "bisect": __import__("bisect"),
        "List": List,
        "Dict": Dict,
        "Tuple": Tuple,
        "Optional": Optional,
        "Any": Any,
    }


def short_repr(value, limit=600):
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def run_assert_statement(statement, global_dict):
    tree = ast.parse(statement)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        exec(statement, global_dict)
        return
    condition = tree.body[0].test
    if (
        isinstance(condition, ast.Compare)
        and len(condition.ops) == 1
        and len(condition.comparators) == 1
        and isinstance(condition.ops[0], ast.Eq)
    ):
        got = eval(compile(ast.Expression(condition.left), "<humaneval_assert>", "eval"), global_dict)
        expected = eval(
            compile(ast.Expression(condition.comparators[0]), "<humaneval_assert>", "eval"),
            global_dict,
        )
        if got != expected:
            raise AssertionError(
                f"expected {short_repr(expected)}, got {short_repr(got)}"
            )
        return
    passed = eval(compile(ast.Expression(condition), "<humaneval_assert>", "eval"), global_dict)
    if not passed:
        raise AssertionError(f"condition evaluated to False: {statement}")


def main():
    payload_path = sys.argv[1]

    with open(payload_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    solution = payload.get("solution", "") or ""
    entry_point = payload.get("entry_point", "") or ""
    visible_tests = payload.get("visible_tests", []) or []

    result_obj = {"status": "FAIL", "message": ""}
    captured = io.StringIO()
    failures = []

    try:
        global_dict = build_exec_env()

        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            exec(solution, global_dict)

            if entry_point and entry_point not in global_dict:
                raise ValueError(f"Function {entry_point} is not defined.")

            if entry_point in global_dict:
                global_dict["candidate"] = global_dict[entry_point]

            for test_item in visible_tests:
                try:
                    if test_item[0] == "assert":
                        run_assert_statement(test_item[1], global_dict)

                    elif test_item[0] == "doctest":
                        expr = test_item[1]
                        expected = test_item[2]
                        got = eval(expr, global_dict)

                        try:
                            expected_val = eval(expected, global_dict)
                            if got != expected_val:
                                failures.append(f"{expr}: expected {expected_val!r}, got {got!r}")
                        except Exception:
                            if str(got) != expected:
                                failures.append(f"{expr}: expected {expected}, got {got!r}")

                except Exception as e:
                    failures.append(f"{test_item}: error {e}")

        if failures:
            result_obj["status"] = "FAIL"
            result_obj["message"] = "\n".join(failures[:5])
        else:
            result_obj["status"] = "PASS"
            result_obj["message"] = "Visible tests passed."

    except Exception as e:
        result_obj["status"] = "FAIL"
        result_obj["message"] = (
            f"Visible-test subprocess error: {str(e)}\n"
            f"Traceback:\n{traceback.format_exc()}\n"
            f"Captured output:\n{captured.getvalue()[-2000:]}"
        )

    print(json.dumps(result_obj, ensure_ascii=False))


if __name__ == "__main__":
    main()
'''
        result_obj = self._run_python_payload_in_subprocess(
            runner_code=runner_code,
            payload={
                "solution": prepared_solution,
                "visible_tests": visible_tests,
                "entry_point": entry_point,
            },
            timeout=timeout,
        )
        return result_obj.get("status") == self.PASS, str(result_obj.get("message", ""))

    def run_visible_tests(self, solution: str, task_text: str, entry_point: str) -> Tuple[bool, str]:
        """
        Run only examples visible in the prompt.
        Do NOT use problem['test'] here.
        """
        solution = self.parse_prediction(solution)
        solution = sanitize(code=solution, entrypoint=entry_point)
        solution = self._add_special_helpers(solution, entry_point)

        visible_tests = self._extract_visible_tests(task_text)
        if not visible_tests:
            return True, "No visible tests found in prompt."

        return self._run_visible_tests_subprocess(
            prepared_solution=solution,
            visible_tests=visible_tests,
            entry_point=entry_point,
            timeout=25,
        )

    def run_public_tests(
        self,
        solution: str,
        task_text: str,
        entry_point: str,
        public_tests: Optional[List[str]] = None,
        public_test_imports: Optional[List[str]] = None,
        timeout: int = 25,
    ) -> Tuple[bool, str]:
        """
        Run HumanEval public tests from data/humaneval_public_test.jsonl.
        Do NOT use problem['test'] here because that is the hidden/final scoring test.
        """
        solution = self.parse_prediction(solution)
        solution = sanitize(code=solution, entrypoint=entry_point)
        solution = self._add_special_helpers(solution, entry_point)

        tests = self._normalize_public_tests(public_tests)
        if not tests:
            tests = self.get_public_tests_by_task_id(
                task_id="",
                entry_point=entry_point,
            )

        if not tests:
            return self.run_visible_tests(
                solution=solution,
                task_text=task_text,
                entry_point=entry_point,
            )

        visible_tests = [("assert", test) for test in tests]
        ok, message = self._run_visible_tests_subprocess(
            prepared_solution=solution,
            visible_tests=visible_tests,
            entry_point=entry_point,
            timeout=max(int(timeout), 1),
        )

        if ok:
            return True, f"Syntax, entry-point, and {len(tests)} public tests passed."

        return False, message

    # ============================================================
    # Execution checking against HumanEval tests
    # ============================================================

    def _run_check_solution_subprocess(
        self,
        prepared_solution: str,
        test: str,
        entry_point: str,
        timeout: int = 45,
    ) -> Tuple[str, str]:
        runner_code = r'''
import contextlib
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
        "collections": __import__("collections"),
        "heapq": __import__("heapq"),
        "bisect": __import__("bisect"),
        "List": List,
        "Dict": Dict,
        "Tuple": Tuple,
        "Optional": Optional,
        "Any": Any,
    }


def main():
    payload_path = sys.argv[1]

    with open(payload_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    solution = payload.get("solution", "") or ""
    test = payload.get("test", "") or ""
    entry_point = payload.get("entry_point", "") or ""

    result_obj = {"status": "FAIL", "message": ""}
    captured = io.StringIO()

    try:
        global_dict = build_exec_env()

        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            exec(solution, global_dict)

            if entry_point not in global_dict:
                raise ValueError(f"Function {entry_point} is not defined in the solution.")

            exec(test, global_dict)

            if "check" not in global_dict:
                raise ValueError("Test code does not define a check function.")

            global_dict["check"](global_dict[entry_point])

        result_obj["status"] = "PASS"
        result_obj["message"] = "The solution passed all test cases."

    except Exception as e:
        result_obj["status"] = "FAIL"
        result_obj["message"] = (
            f"Error: {str(e)}\n"
            f"Traceback:\n{traceback.format_exc()}\n"
            f"Captured output:\n{captured.getvalue()[-2000:]}"
        )

    print(json.dumps(result_obj, ensure_ascii=False))


if __name__ == "__main__":
    main()
'''
        result_obj = self._run_python_payload_in_subprocess(
            runner_code=runner_code,
            payload={
                "solution": prepared_solution,
                "test": str(test or ""),
                "entry_point": entry_point,
            },
            timeout=timeout,
        )

        status = result_obj.get("status", self.FAIL)
        message = str(result_obj.get("message", ""))
        return (self.PASS if status == self.PASS else self.FAIL), message

    def check_solution(self, solution: str, test: str, entry_point: str):
        """
        Execute the predicted solution against HumanEval's test function.
        This is used only for final scoring.
        """
        solution = self.parse_prediction(solution)
        solution = sanitize(code=solution, entrypoint=entry_point)
        solution = self._add_special_helpers(solution, entry_point)

        result = self._run_check_solution_subprocess(
            prepared_solution=solution,
            test=test,
            entry_point=entry_point,
            timeout=45,
        )

        if result[0] != self.PASS:
            with open("error.log", "a", encoding="utf-8") as log_file:
                log_file.write(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} - "
                    f"Solution:\n{solution}\nTest:\n{test}\nMessage:\n{result[1]}\n"
                )

        return result

    def is_correct(self, pred_answer: Any, gold_answer: Any) -> bool:
        """
        Used by evaluate.py:
        pred_answer: parsed code string
        gold_answer: dict returned by get_gold_answer()
        """
        if not isinstance(gold_answer, dict):
            return False

        entry_point = str(gold_answer.get("entry_point", "") or "")
        test = str(gold_answer.get("test", "") or "")

        if not entry_point or not test:
            return False

        ret = self.check_solution(str(pred_answer or ""), test, entry_point)
        return ret[0] == self.PASS


    def calculate_score(self, expected_output: Any, prediction: Any) -> Tuple[float, str]:
        parsed_prediction = self.parse_prediction(str(prediction or ""))
        score = 1.0 if self.is_correct(parsed_prediction, expected_output) else 0.0
        return score, parsed_prediction

    def postprocess_generation(
        self,
        raw_output: str,
        task_text: str,
        final_layer_outputs: Optional[List[Dict[str, Any]]] = None,
        gold_answer: Any = None,
        call_llm_fn=None,
        generator_cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str, Dict[str, int]]:
        """
        HumanEval-specific post-processing:
        1. Extract code from generator output.
        2. Run the separate public tests, falling back to prompt examples only
           when no public tests are available.
        3. If those visible tests fail, optionally call the LLM to repair.
        4. Return final parsed code, augmented raw output, and extra token stats.

        Important:
        This function must NOT use gold_answer["test"] for repair.
        problem["test"] is only for final scoring in is_correct().
        """
        generator_cfg = generator_cfg or {}

        pred_code = self.parse_prediction(raw_output)
        initial_pred_code = pred_code
        augmented_raw = raw_output

        extra_tokens = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

        if not isinstance(gold_answer, dict):
            return pred_code, augmented_raw, extra_tokens

        entry_point = str(gold_answer.get("entry_point", "") or "")
        if not entry_point:
            return pred_code, augmented_raw, extra_tokens

        # Whether to run public/visible-test repair.
        if not bool(generator_cfg.get("visible_test_repair", True)):
            return pred_code, augmented_raw, extra_tokens

        max_repair_rounds = int(generator_cfg.get("max_repair_rounds", 2))
        if max_repair_rounds <= 0:
            return pred_code, augmented_raw, extra_tokens

        public_tests = list(gold_answer.get("public_tests", []) or [])
        public_imports = list(gold_answer.get("public_test_imports", []) or [])
        last_feedback = ""

        def test_candidate(candidate: str, test_round: int) -> bool:
            nonlocal augmented_raw, last_feedback
            if public_tests:
                ok, feedback = self.run_public_tests(
                    solution=candidate,
                    task_text=task_text,
                    entry_point=entry_point,
                    public_tests=public_tests,
                    public_test_imports=public_imports,
                    timeout=int(generator_cfg.get("public_test_timeout", 25)),
                )
                marker = "PUBLIC_TEST"
            else:
                ok, feedback = self.run_visible_tests(
                    solution=candidate,
                    task_text=task_text,
                    entry_point=entry_point,
                )
                marker = "VISIBLE_TEST"
            last_feedback = str(feedback or "")
            augmented_raw += (
                f"\n\n[{marker}_ROUND_{test_round}]\n"
                f"passed={ok}\n"
                f"feedback:\n{feedback}\n"
            )
            return bool(ok)

        if test_candidate(pred_code, 0):
            return pred_code, augmented_raw, extra_tokens

        if call_llm_fn is None:
            return initial_pred_code, augmented_raw, extra_tokens

        for repair_round in range(max_repair_rounds):

            repair_prompt = self.build_code_repair_prompt(
                task_text=task_text,
                previous_code=pred_code,
                feedback=last_feedback,
                final_layer_outputs=final_layer_outputs,
            )

            repair_result = call_llm_fn(
                base_url=generator_cfg["base_url"],
                model=generator_cfg["model"],
                system_prompt="You repair Python code. Return only valid Python code.",
                user_prompt=repair_prompt,
                temperature=0.0,
                max_tokens=int(generator_cfg.get("repair_max_tokens", generator_cfg.get("max_tokens", 512))),
                top_p=1.0,
                timeout=int(generator_cfg.get("timeout", 180)),
                api_key=generator_cfg.get("api_key", None),
            )

            repaired_raw = repair_result["text"].strip()
            repaired_code = self.parse_prediction(repaired_raw)

            augmented_raw += (
                f"\n\n[REPAIR_OUTPUT_ROUND_{repair_round}]\n"
                f"{repaired_raw}\n"
            )

            extra_tokens["prompt_tokens"] += int(repair_result.get("prompt_tokens", 0) or 0)
            extra_tokens["completion_tokens"] += int(repair_result.get("completion_tokens", 0) or 0)
            extra_tokens["total_tokens"] += int(repair_result.get("total_tokens", 0) or 0)

            if _is_structurally_unchanged_python(pred_code, repaired_code):
                augmented_raw += (
                    "\n[REPAIR_UNCHANGED]\n"
                    "The repair did not change executable Python structure; retry with a targeted behavior change.\n"
                )
                last_feedback = (
                    f"{last_feedback}\n\n"
                    "IMPORTANT: The previous repair was structurally unchanged and therefore cannot resolve "
                    "the failed test. Change the relevant executable logic, not only formatting or comments."
                )
                continue

            if test_candidate(repaired_code, repair_round + 1):
                return repaired_code, augmented_raw, extra_tokens

            pred_code = repaired_code

        augmented_raw += (
            "\n\n[REPAIR_FALLBACK]\n"
            "All repaired candidates failed visible tests; retained initial prediction.\n"
        )
        return initial_pred_code, augmented_raw, extra_tokens
