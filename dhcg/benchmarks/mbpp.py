import ast
import os
import re
import json
import subprocess
import sys
import tempfile
import time
import traceback
import logging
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


class MBPPBenchmark(BaseBenchmark):
    def __init__(self, name: str, file_path: str, log_path: str):
        super().__init__(name, file_path, log_path)

        self.public_test_map: Dict[str, Dict[str, Any]] = {}
        self.public_test_file: str = ""
        self._try_load_default_public_tests(name=name, file_path=file_path)
        self._index_public_tests_by_dataset_order(file_path=file_path)

    class TimeoutError(Exception):
        pass

    # ============================================================
    # Basic interfaces
    # ============================================================

    def get_problem_id(self, problem: Dict[str, Any]) -> str:
        return str(problem.get("task_id", problem.get("id", "")))

    def get_input_text(self, problem: Dict[str, Any]):
        return problem

    def get_graph_input_text(self, problem: Dict[str, Any]) -> str:
        return str(problem.get("prompt", ""))

    def get_task_text(self, problem: Dict[str, Any]) -> str:
        return str(problem.get("prompt", ""))

    def get_gold_answer(self, problem: Dict[str, Any]) -> Dict[str, Any]:
        public_tests, public_imports = self.get_public_tests_for_problem(problem)
        public_test_file = str(
            problem.get("public_test_file", self.public_test_file) or self.public_test_file
        )

        return {
            "task_id": problem.get("task_id", problem.get("id", "")),
            "entry_point": problem.get("entry_point", ""),

            # Final scoring tests. Do NOT use these for repair.
            "test": problem.get("test", ""),
            "test_list": problem.get("test_list", []),
            "test_imports": problem.get("test_imports", []),

            "code": problem.get("code", ""),
            "prompt": problem.get("prompt", ""),

            # Public tests used for non-leaking repair.
            "public_tests": public_tests,
            "public_test_imports": public_imports,
            "public_test_file": public_test_file,
        }

    # ============================================================
    # Public test loading
    # ============================================================

    def _candidate_public_test_paths(self, name: str, file_path: str) -> List[str]:
        candidates: List[str] = []

        file_path = str(file_path or "").strip()
        name = str(name or "mbpp").strip()

        if file_path:
            if os.path.isdir(file_path):
                base_dir = file_path
            else:
                base_dir = os.path.dirname(file_path)

            if base_dir:
                candidates.extend([
                    os.path.join(base_dir, f"{name}_public_test.jsonl"),
                    os.path.join(base_dir, f"{name.lower()}_public_test.jsonl"),
                    os.path.join(base_dir, "mbpp_public_test.jsonl"),
                    os.path.join(base_dir, "MBPP_public_test.jsonl"),
                    os.path.join(base_dir, "mbpp_public_tests.jsonl"),
                    os.path.join(base_dir, "MBPP_public_tests.jsonl"),
                ])

        candidates.extend([
            "data/mbpp_public_test.jsonl",
            "data/MBPP_public_test.jsonl",
            "data/mbpp_public_tests.jsonl",
            "data/MBPP_public_tests.jsonl",
        ])

        out = []
        seen = set()
        for p in candidates:
            if p not in seen:
                out.append(p)
                seen.add(p)

        return out

    def _normalize_test_items(self, value: Any) -> List[str]:
        """
        Normalize test field into a list of executable Python test blocks.

        Supports:
        - "assert candidate(...) == ..."
        - ["assert candidate(...) == ..."]
        - multiline string
        - def check(candidate): ...
        - dict wrappers
        """
        tests: List[str] = []

        if value is None:
            return tests

        if isinstance(value, str):
            text = value.strip()
            if not text:
                return tests

            lines = [x.strip() for x in text.splitlines() if x.strip()]

            if "def check" in text:
                return [text]

            if len(lines) > 1:
                only_simple_lines = all(
                    x.startswith("assert ")
                    or x.startswith("import ")
                    or x.startswith("from ")
                    for x in lines
                )
                if only_simple_lines:
                    return lines
                return [text]

            return [text]

        if isinstance(value, list):
            for x in value:
                if isinstance(x, str):
                    s = x.strip()
                    if s:
                        tests.append(s)

                elif isinstance(x, dict):
                    for key in [
                        "public_test",
                        "public_tests",
                        "public_test_list",
                        "test",
                        "test_list",
                        "tests",
                        "assertions",
                        "assertion",
                        "assert",
                        "code",
                    ]:
                        if key in x and str(x[key]).strip():
                            tests.extend(self._normalize_test_items(x[key]))
                            break

            return tests

        return tests

    def _normalize_import_items(self, value: Any) -> List[str]:
        imports: List[str] = []

        if value is None:
            return imports

        if isinstance(value, str):
            for line in value.splitlines():
                line = line.strip()
                if line:
                    imports.append(line)
            return imports

        if isinstance(value, list):
            for x in value:
                s = str(x).strip()
                if s:
                    imports.append(s)
            return imports

        return imports

    def load_public_tests(self, public_test_file: str) -> None:
        """
        Load MBPP public tests.

        Supported formats:
        1. {"task_id": 11, "test": ["assert candidate(...) == ..."]}
        2. {"id": 11, "public_tests": [...]}
        3. {"entry_point": "tuple_to_int", "test": ["assert candidate((1,2,3))==123"]}

        This function indexes by both task_id and entry_point.
        """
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

                task_id = obj.get("task_id", obj.get("id", obj.get("problem_id", "")))
                task_id = str(task_id).strip()

                entry_point = str(obj.get("entry_point", "") or "").strip()

                test_value = None
                for key in [
                    "public_test",
                    "public_tests",
                    "public_test_list",
                    "test",
                    "test_list",
                    "tests",
                    "assertions",
                ]:
                    if key in obj:
                        test_value = obj[key]
                        break

                tests = self._normalize_test_items(test_value)
                imports = self._normalize_import_items(
                    obj.get("test_imports", obj.get("imports", []))
                )

                if not tests:
                    continue

                item = {
                    "tests": tests,
                    "test_imports": imports,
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

                # Fallback index by line number, useful only if aligned by order.
                self.public_test_map[f"line::{line_idx}"] = item

                if indexed:
                    loaded += 1

        if loaded > 0:
            self.public_test_file = public_test_file
            logger.info(f"Loaded MBPP public tests: {loaded} items from {public_test_file}")

    def _try_load_default_public_tests(self, name: str, file_path: str) -> None:
        for p in self._candidate_public_test_paths(name=name, file_path=file_path):
            if os.path.exists(p):
                self.load_public_tests(p)
                if self.public_test_map:
                    return

    def _index_public_tests_by_dataset_order(self, file_path: str) -> None:
        """Attach entry-point-only public tests to task IDs by alignment."""
        file_path = str(file_path or "").strip()
        if not file_path or not os.path.isfile(file_path) or not self.public_test_map:
            return

        problem_rows: List[Dict[str, Any]] = []
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            problem_rows.append(obj)
        except Exception:
            return

        public_rows = []
        line_idx = 0
        while True:
            item = self.public_test_map.get(f"line::{line_idx}")
            if item is None:
                break
            public_rows.append(item)
            line_idx += 1

        if not problem_rows or len(problem_rows) > len(public_rows):
            return

        problem_entry_points = [
            str(row.get("entry_point", "") or "").strip()
            for row in problem_rows
        ]
        aligned_offset: Optional[int] = None
        for offset in range(len(public_rows) - len(problem_rows) + 1):
            if all(
                problem_entry_points[idx]
                and problem_entry_points[idx]
                == str(public_rows[offset + idx].get("entry_point", "") or "").strip()
                for idx in range(len(problem_rows))
            ):
                aligned_offset = offset
                break

        if aligned_offset is None:
            return

        indexed = 0
        for idx, problem in enumerate(problem_rows):
            task_id = str(problem.get("task_id", problem.get("id", "")) or "").strip()
            if not task_id:
                continue
            aligned_item = dict(public_rows[aligned_offset + idx])
            official_tests = self._normalize_test_items(problem.get("test_list", []))
            if official_tests:
                aligned_item["tests"] = [official_tests[0]]
                aligned_item["test_imports"] = self._normalize_import_items(
                    problem.get("test_imports", [])
                )
            aligned_item["task_id"] = task_id
            self.public_test_map[f"task_id::{task_id}"] = aligned_item
            indexed += 1

        if indexed:
            logger.info(
                f"Aligned {indexed} MBPP public tests to task_id from {file_path} "
                f"at public-test offset {aligned_offset}"
            )

    def get_public_tests_by_task_id(
        self,
        task_id: Any,
        entry_point: Any = "",
    ) -> Tuple[List[str], List[str]]:
        task_id = str(task_id or "").strip()
        entry_point = str(entry_point or "").strip()

        item = {}

        if task_id:
            item = self.public_test_map.get(f"task_id::{task_id}", {})

        if not item and entry_point:
            item = self.public_test_map.get(f"entry_point::{entry_point}", {})

        tests = list(item.get("tests", []) or [])
        imports = list(item.get("test_imports", []) or [])

        return tests, imports

    def get_public_tests_for_problem(self, problem: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        """
        Public tests come from:
        1. problem['public_test'] / problem['public_tests'] / problem['public_test_list'];
        2. loaded public_test jsonl by task_id;
        3. loaded public_test jsonl by entry_point.

        Important:
        Do NOT use problem['test'] here, because that is final scoring test.
        """
        task_id = self.get_problem_id(problem)
        entry_point = str(problem.get("entry_point", "") or "").strip()

        direct_test_value = None
        for key in ["public_test", "public_tests", "public_test_list"]:
            if key in problem:
                direct_test_value = problem[key]
                break

        tests = self._normalize_test_items(direct_test_value)
        imports = self._normalize_import_items(
            problem.get("public_test_imports", problem.get("test_imports", []))
        )

        if tests:
            return tests, imports

        return self.get_public_tests_by_task_id(
            task_id=task_id,
            entry_point=entry_point,
        )

    # ============================================================
    # Generator / extraction / repair prompts
    # ============================================================

    def build_generator_prompt(
        self,
        task_text: str,
        final_layer_outputs: List[Dict[str, Any]],
    ) -> str:
        return build_python_code_generator_prompt(task_text, final_layer_outputs)

    def build_extraction_prompt(self, raw_output: str, task_text: str = "") -> str:
        return (
            "You are a code extraction module for an MBPP Python programming task.\n"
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
        return self.build_extraction_prompt(raw_output=raw_output, task_text=task_text)

    def build_code_repair_prompt(
        self,
        task_text: str,
        previous_code: str,
        feedback: str,
        final_layer_outputs: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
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
            "You are a code repair module for an MBPP Python programming task.\n"
            "Your job is to fix the Python function using the task, prior agent outputs, and public-test feedback.\n"
            "Do NOT use or infer hidden tests.\n\n"

            "Treat a failed public test as an observed defect, not optional advice: identify the failing behavior "
            "and change the relevant executable logic.\n\n"

            "Task prompt:\n"
            f"{task_text}\n\n"

            "Final-layer agent outputs:\n"
            f"{joined}\n\n"

            "Previous code:\n"
            f"{previous_code}\n\n"

            "Public-test feedback:\n"
            f"{feedback}\n\n"

            "Repair rules:\n"
            "1. Output ONLY Python code.\n"
            "2. Preserve the required function name and signature from the task prompt.\n"
            "3. Do NOT output markdown code fences.\n"
            "4. Do NOT output explanations, tests, examples, or [ANSWER] tags.\n"
            "5. Fix the implementation so it satisfies the task and public examples/tests.\n"
            "6. Do NOT add a check function or test code.\n\n"
            "7. After failed feedback, do NOT return the same or a formatting-only equivalent implementation; "
            "make the relevant behavior change.\n"
            "8. Before returning, verify that the reported failing input would now produce the expected result and "
            "that the code is syntactically complete.\n\n"

            "Return only the complete corrected Python function implementation."
        )

    # ============================================================
    # Prediction parsing
    # ============================================================

    def parse_prediction(self, raw_output: str) -> str:
        text = str(raw_output or "").strip()

        if not text:
            return ""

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

        answer_match = re.search(
            r"\[ANSWER\]\s*:\s*(.*)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if answer_match:
            text = answer_match.group(1).strip()

        # Preserve complete executable programs. MBPP solutions may rely on
        # module constants, helper functions, or classes defined before the
        # requested entry point.
        try:
            tree = ast.parse(text)
            if any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                for node in tree.body
            ):
                return text
        except SyntaxError:
            pass

        return extract_python_code_with_leading_context(text)

    def repair_prediction(self, raw_output: str, task_text: str = "") -> str:
        return self.parse_prediction(raw_output)

    def extract_answer(self, raw_output: str, task_text: str = "") -> str:
        return self.parse_prediction(raw_output)

    def postprocess_answer(self, raw_output: str) -> str:
        return self.parse_prediction(raw_output)

    # ============================================================
    # Execution environment
    # ============================================================

    def _build_exec_env(self) -> Dict[str, Any]:
        collections_mod = __import__("collections")

        return {
            "__builtins__": __builtins__,

            "math": __import__("math"),
            "hashlib": __import__("hashlib"),
            "re": __import__("re"),
            "itertools": __import__("itertools"),
            "functools": __import__("functools"),
            "collections": collections_mod,
            "heapq": __import__("heapq"),
            "bisect": __import__("bisect"),
            "random": __import__("random"),

            "List": List,
            "Dict": Dict,
            "Tuple": Tuple,
            "Optional": Optional,
            "Any": Any,

            "Counter": collections_mod.Counter,
            "defaultdict": collections_mod.defaultdict,
            "deque": collections_mod.deque,
        }

    def _extract_visible_tests(self, task_text: str) -> List[Tuple]:
        visible_tests: List[Tuple] = []
        text = str(task_text or "")

        for line in text.splitlines():
            s = line.strip()
            if s.startswith("assert "):
                visible_tests.append(("assert", s))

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

    def _run_prompt_visible_tests(
        self,
        global_dict: Dict[str, Any],
        task_text: str,
    ) -> List[str]:
        failures = []
        visible_tests = self._extract_visible_tests(task_text)

        for test_item in visible_tests:
            try:
                if test_item[0] == "assert":
                    _, stmt = test_item
                    exec(stmt, global_dict)

                elif test_item[0] == "doctest":
                    _, expr, expected = test_item
                    got = eval(expr, global_dict)

                    try:
                        expected_val = eval(expected, global_dict)
                        if got != expected_val:
                            failures.append(
                                f"{expr}: expected {expected_val!r}, got {got!r}"
                            )
                    except Exception:
                        if str(got) != expected:
                            failures.append(
                                f"{expr}: expected {expected}, got {got!r}"
                            )

            except Exception as e:
                failures.append(f"{test_item}: error {e}")

        return failures

    # ============================================================
    # Execution helpers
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

    def _run_mbpp_tests_subprocess(
        self,
        prepared_solution: str,
        entry_point: str,
        test_blocks: Optional[List[str]] = None,
        test_imports: Optional[List[str]] = None,
        prompt_visible_tests: Optional[List[Tuple]] = None,
        timeout: int = 20,
    ) -> Tuple[bool, str]:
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
        "random": __import__("random"),
        "List": List,
        "Dict": Dict,
        "Tuple": Tuple,
        "Optional": Optional,
        "Any": Any,
        "Counter": collections.Counter,
        "defaultdict": collections.defaultdict,
        "deque": collections.deque,
    }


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
            return abs(left - right) <= max(
                1e-12,
                1e-12 * max(abs(left), abs(right)),
            )
        return left == right
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            dhcg_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            dhcg_equal(left[key], right[key]) for key in left
        )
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
    return compile(tree, "<mbpp_test>", "exec"), harness_name


def short_repr(value, limit=600):
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def run_single_assert(test_block, global_dict):
    tree = ast.parse(test_block)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return False

    assertion = tree.body[0]
    condition = assertion.test
    if (
        isinstance(condition, ast.Compare)
        and len(condition.ops) == 1
        and len(condition.comparators) == 1
        and isinstance(condition.ops[0], ast.Eq)
    ):
        got = eval(compile(ast.Expression(condition.left), "<mbpp_assert>", "eval"), global_dict)
        expected = eval(
            compile(ast.Expression(condition.comparators[0]), "<mbpp_assert>", "eval"),
            global_dict,
        )
        if not dhcg_equal(got, expected):
            raise AssertionError(
                f"expected {short_repr(expected)}, got {short_repr(got)}"
            )
        return True

    passed = eval(compile(ast.Expression(condition), "<mbpp_assert>", "eval"), global_dict)
    if not passed:
        raise AssertionError(f"condition evaluated to False: {test_block}")
    return True


def run_test_block(test_block, global_dict, entry_point):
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


def run_prompt_visible_tests(visible_tests, global_dict):
    failures = []

    for test_item in visible_tests:
        try:
            if test_item[0] == "assert":
                exec(test_item[1], global_dict)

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

    return failures


def main():
    payload_path = sys.argv[1]

    with open(payload_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    solution = payload.get("solution", "") or ""
    entry_point = payload.get("entry_point", "") or ""
    test_blocks = payload.get("test_blocks", []) or []
    test_imports = payload.get("test_imports", []) or []
    prompt_visible_tests = payload.get("prompt_visible_tests", []) or []

    result_obj = {"status": "FAIL", "message": ""}
    captured = io.StringIO()
    failures = []

    try:
        global_dict = build_exec_env()

        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            exec(solution, global_dict)

            if entry_point not in global_dict:
                raise ValueError(f"Function {entry_point} is not defined.")

            if not callable(global_dict[entry_point]):
                raise ValueError(f"{entry_point} is defined but is not callable.")

            global_dict["candidate"] = global_dict[entry_point]

            failures.extend(
                f"[Prompt visible test] {x}"
                for x in run_prompt_visible_tests(prompt_visible_tests, global_dict)
            )

            for import_stmt in test_imports:
                try:
                    exec(str(import_stmt), global_dict)
                except Exception as e:
                    failures.append(f"[Test import] {import_stmt}: error {e}")

            for idx, test_block in enumerate(test_blocks):
                try:
                    run_test_block(test_block, global_dict, entry_point)
                except Exception as e:
                    failures.append(f"[Test {idx}] {test_block}: error {e}")

        if failures:
            result_obj["status"] = "FAIL"
            result_obj["message"] = "\n".join(failures[:8])
        else:
            result_obj["status"] = "PASS"
            result_obj["message"] = "All subprocess tests passed."

    except Exception as e:
        result_obj["status"] = "FAIL"
        result_obj["message"] = (
            f"Subprocess test error: {str(e)}\n"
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
                "entry_point": entry_point,
                "test_blocks": list(test_blocks or []),
                "test_imports": list(test_imports or []),
                "prompt_visible_tests": list(prompt_visible_tests or []),
            },
            timeout=timeout,
        )
        return result_obj.get("status") == self.PASS, str(result_obj.get("message", ""))

    # ============================================================
    # Public tests for repair
    # ============================================================

    def run_public_tests(
        self,
        solution: str,
        task_text: str,
        entry_point: str,
        public_tests: Optional[List[str]] = None,
        public_test_imports: Optional[List[str]] = None,
        timeout: int = 15,
    ) -> Tuple[bool, str]:
        solution = self.parse_prediction(solution)
        solution = sanitize(code=solution, entrypoint=entry_point)

        visible_tests = self._extract_visible_tests(task_text)
        public_tests = public_tests or []
        public_test_imports = public_test_imports or []

        ok, message = self._run_mbpp_tests_subprocess(
            prepared_solution=solution,
            entry_point=entry_point,
            test_blocks=public_tests,
            test_imports=public_test_imports,
            prompt_visible_tests=visible_tests,
            timeout=max(int(timeout), 1) + 10,
        )

        if not ok:
            return False, message

        if public_tests:
            return (
                True,
                f"Syntax, entry-point, visible examples, and {len(public_tests)} public tests passed.",
            )

        if visible_tests:
            return (
                True,
                f"Syntax, entry-point, and {len(visible_tests)} prompt visible examples passed.",
            )

        return True, "No public tests found; syntax and entry-point checks passed."

    def run_visible_tests(
        self,
        solution: str,
        task_text: str,
        entry_point: str,
    ) -> Tuple[bool, str]:
        return self.run_public_tests(
            solution=solution,
            task_text=task_text,
            entry_point=entry_point,
            public_tests=[],
            public_test_imports=[],
        )

    # ============================================================
    # Final scoring against MBPP official tests
    # ============================================================

    def check_solution(self, solution: str, test: Any, entry_point: str):
        solution = self.parse_prediction(solution)
        solution = sanitize(code=solution, entrypoint=entry_point)

        test_blocks = self._normalize_test_items(test)

        if not test_blocks:
            result = (self.FAIL, "No final test cases found.")
        else:
            ok, message = self._run_mbpp_tests_subprocess(
                prepared_solution=solution,
                entry_point=entry_point,
                test_blocks=test_blocks,
                test_imports=[],
                prompt_visible_tests=[],
                timeout=25,
            )
            result = (
                self.PASS if ok else self.FAIL,
                "The solution passed all test cases." if ok else message,
            )

        if result[0] != self.PASS:
            with open("error.log", "a", encoding="utf-8") as log_file:
                log_file.write(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} - "
                    f"Solution:\n{solution}\nTest:\n{test}\nMessage:\n{result[1]}\n"
                )

        return result

    def is_correct(self, pred_answer: Any, gold_answer: Any) -> bool:
        if not isinstance(gold_answer, dict):
            return False

        entry_point = str(gold_answer.get("entry_point", "") or "")
        test = gold_answer.get("test", "")

        if not entry_point or not test:
            return False

        ret = self.check_solution(str(pred_answer or ""), test, entry_point)
        return ret[0] == self.PASS

    # ============================================================
    # Optional post-processing with public-test repair
    # ============================================================

    def postprocess_generation(
        self,
        raw_output: str,
        task_text: str,
        final_layer_outputs: Optional[List[Dict[str, Any]]] = None,
        gold_answer: Any = None,
        call_llm_fn=None,
        generator_cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str, Dict[str, int]]:
        generator_cfg = generator_cfg or {}

        public_test_file = str(generator_cfg.get("public_test_file", "") or "").strip()
        if public_test_file and public_test_file != self.public_test_file:
            self.load_public_tests(public_test_file)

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
        task_id = str(gold_answer.get("task_id", "") or "")

        if not entry_point:
            return pred_code, augmented_raw, extra_tokens

        public_tests = list(gold_answer.get("public_tests", []) or [])
        public_imports = list(gold_answer.get("public_test_imports", []) or [])

        if not public_tests:
            loaded_tests, loaded_imports = self.get_public_tests_by_task_id(
                task_id=task_id,
                entry_point=entry_point,
            )
            public_tests = loaded_tests
            public_imports = loaded_imports

        repair_enabled = generator_cfg.get(
            "visible_test_repair",
            generator_cfg.get("code_repair", True),
        )
        if not bool(repair_enabled):
            return pred_code, augmented_raw, extra_tokens

        max_repair_rounds = int(generator_cfg.get("max_repair_rounds", 2))
        if max_repair_rounds <= 0:
            return pred_code, augmented_raw, extra_tokens

        public_test_timeout = int(generator_cfg.get("public_test_timeout", 15))

        public_test_file_label = str(
            gold_answer.get("public_test_file", self.public_test_file)
            or self.public_test_file
        )
        last_feedback = ""

        def test_candidate(candidate: str, test_round: int) -> bool:
            nonlocal augmented_raw, last_feedback
            ok, feedback = self.run_public_tests(
                solution=candidate,
                task_text=task_text,
                entry_point=entry_point,
                public_tests=public_tests,
                public_test_imports=public_imports,
                timeout=public_test_timeout,
            )
            last_feedback = str(feedback or "")
            augmented_raw += (
                f"\n\n[PUBLIC_TEST_ROUND_{test_round}]\n"
                f"passed={ok}\n"
                f"num_public_tests={len(public_tests)}\n"
                f"public_test_file={public_test_file_label}\n"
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
            "All repaired candidates failed public tests; retained initial prediction.\n"
        )
        return initial_pred_code, augmented_raw, extra_tokens


    def calculate_score(self, expected_output: Any, prediction: Any) -> Tuple[float, str]:
        parsed_prediction = self.parse_prediction(str(prediction or ""))
        score = 1.0 if self.is_correct(parsed_prediction, expected_output) else 0.0
        return score, parsed_prediction
