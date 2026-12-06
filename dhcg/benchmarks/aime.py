import re
import hashlib
import logging
from typing import Any, Callable, List, Optional, Tuple


from dhcg.benchmarks.benchmark import BaseBenchmark
from dhcg.benchmarks.generator_prompts import build_math_generator_prompt
logger = logging.getLogger(__name__)


class AIMEBenchmark(BaseBenchmark):
    def __init__(self, name: str, file_path: str, log_path: str):
        super().__init__(name, file_path, log_path)

    # ============================================================
    # Basic helpers
    # ============================================================

    def normalize_answer(self, text: Any) -> str:
        """
        Normalize an AIME answer to an integer string.

        AIME answers are non-negative integers, usually in [0, 999].
        This function accepts common model output forms such as:
          - 204
          - "[ANSWER]: 204"
          - "\\boxed{204}"
          - "The answer is 204."
          - "204.0"
          - "007"
        and returns "204", "7", etc.

        If no valid integer answer is found, returns "INVALID".
        """
        if text is None:
            return "INVALID"

        raw = str(text).strip()
        if not raw:
            return "INVALID"

        # Direct numeric values, including Python int / float-like strings.
        direct = raw.replace(",", "")
        if re.fullmatch(r"[+-]?\d+", direct):
            try:
                val = int(direct)
                return str(val) if 0 <= val <= 999 else "INVALID"
            except Exception:
                pass

        if re.fullmatch(r"[+-]?\d+\.0+", direct):
            try:
                val = int(float(direct))
                return str(val) if 0 <= val <= 999 else "INVALID"
            except Exception:
                pass

        patterns = [
            # Explicit final answer markers.
            r"\[ANSWER\]\s*:\s*([+-]?\d{1,4})(?:\.0+)?\b",
            r"\[FINAL_ANSWER\]\s*:\s*([+-]?\d{1,4})(?:\.0+)?\b",
            r"\[FINISH\]\s*:\s*([+-]?\d{1,4})(?:\.0+)?\b",
            r"FINAL\s*ANSWER\s*[:：]?\s*([+-]?\d{1,4})(?:\.0+)?\b",
            r"ANSWER\s*[:：]?\s*([+-]?\d{1,4})(?:\.0+)?\b",
            r"FINAL\s*ANSWER\s+IS\s+([+-]?\d{1,4})(?:\.0+)?\b",
            r"THE\s+ANSWER\s+IS\s+([+-]?\d{1,4})(?:\.0+)?\b",
            r"ANSWER\s+IS\s+([+-]?\d{1,4})(?:\.0+)?\b",
            # Common math formatting.
            r"\\boxed\s*\{\s*([+-]?\d{1,4})(?:\.0+)?\s*\}",
            r"\bboxed\s*\{\s*([+-]?\d{1,4})(?:\.0+)?\s*\}",
        ]

        for pat in patterns:
            matches = re.findall(pat, raw, flags=re.IGNORECASE | re.DOTALL)
            if matches:
                try:
                    val = int(str(matches[-1]).replace(",", ""))
                    return str(val) if 0 <= val <= 999 else "INVALID"
                except Exception:
                    pass

        # Fallback: use the last standalone integer in the text. This is useful
        # when the generator follows the instruction imperfectly but ends with a number.
        cleaned = raw.replace(",", "")
        candidates = re.findall(
            r"(?<![\w.])([+-]?\d{1,4})(?:\.0+)?(?=\s*(?:$|[.!?。；;，,)]))(?!\.\d)",
            cleaned,
        )
        for cand in reversed(candidates):
            try:
                val = int(cand)
                if 0 <= val <= 999:
                    return str(val)
            except Exception:
                continue

        return "INVALID"

    # ============================================================
    # New benchmark-style interfaces for layered graph pipeline
    # ============================================================

    def get_task_text(self, problem: dict) -> str:
        return str(problem["problem"]).strip()

    def get_input_text(self, problem: dict) -> str:
        return self.get_task_text(problem)

    def get_graph_input_text(self, problem: dict) -> str:
        return self.get_task_text(problem)

    def get_problem_id(self, problem: dict):
        if "id" in problem:
            return str(problem["id"])

        raw = str(problem.get("problem", "UNKNOWN_AIME_PROBLEM"))
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def get_gold_answer(self, problem: dict) -> str:
        return self.normalize_answer(problem.get("answer", ""))

    def parse_prediction(self, raw_output: str) -> str:
        raw_text = str(raw_output or "").strip()
        if not raw_text:
            return "INVALID"

        # Prefer the last nonempty line because the generator is instructed to
        # end with [ANSWER]: <integer>.
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        if lines:
            last_line = lines[-1]
            pred = self.normalize_answer(last_line)
            if pred != "INVALID":
                return pred

        # Fallback to full output.
        return self.normalize_answer(raw_text)

    def is_correct(self, prediction: Any, gold_answer: Any) -> bool:
        pred = self.normalize_answer(prediction)
        gold = self.normalize_answer(gold_answer)
        return pred != "INVALID" and gold != "INVALID" and pred == gold

    # ============================================================
    # Dataset-specific final generator prompt
    # ============================================================

    def build_generator_prompt(self, task_text: str, final_layer_outputs: List[dict]) -> str:
        return build_math_generator_prompt(
            task_text=task_text,
            final_layer_outputs=final_layer_outputs,
            benchmark_name="AIME",
            boxed_answer_format="\\boxed{<integer>}",
            answer_guidance=(
                "The boxed answer must be a single integer from 0 to 999."
            ),
        )

    # ============================================================
    # Score interface
    # ============================================================

    def calculate_score(self, expected_output: Any, prediction: Any) -> Tuple[float, Any]:
        pred = self.normalize_answer(prediction)
        gold = self.normalize_answer(expected_output)
        score = 1.0 if pred != "INVALID" and gold != "INVALID" and pred == gold else 0.0
        return score, pred


    def repair_prediction(self, raw_output: str, task_text: str) -> str:
        """
        Benchmark-specific deterministic repair.
        Do not call model again.
        Only extract an integer answer from common answer forms.
        """
        return self.normalize_answer(raw_output)
