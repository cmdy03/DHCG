import json
import logging
import re
from typing import Any, Callable, List, Optional, Tuple


from dhcg.benchmarks.benchmark import BaseBenchmark
from dhcg.benchmarks.generator_prompts import build_multiple_choice_generator_prompt

try:
    from metagpt.logs import logger
except Exception:
    logger = logging.getLogger(__name__)
    if not logger.handlers:
        logging.basicConfig(level=logging.INFO)


class MMLUBenchmark(BaseBenchmark):
    def __init__(self, name: str, file_path: str, log_path: str):
        super().__init__(name, file_path, log_path)

    # ============================================================
    # Multiple-choice helpers
    # ============================================================

    VALID_CHOICES = {"A", "B", "C", "D"}
    BENCHMARK_DISPLAY_NAME = "MMLU multiple-choice"

    def choice_letters(self) -> List[str]:
        return sorted(
            str(choice).strip().upper()
            for choice in self.VALID_CHOICES
            if len(str(choice).strip()) == 1
        )

    def choice_regex_class(self) -> str:
        return re.escape("".join(self.choice_letters()))

    def choice_slash_text(self) -> str:
        return "/".join(self.choice_letters())

    def choice_csv_text(self) -> str:
        return ", ".join(self.choice_letters())

    def strip_markdown_fence(self, text: str) -> str:
        text = str(text or "").strip()

        fence_match = re.search(
            r"```(?:json|text|plaintext|markdown)?\s*(.*?)\s*```",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if fence_match:
            return fence_match.group(1).strip()

        text = re.sub(r"^```(?:json|text|plaintext|markdown)?\s*", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"\s*```$", "", text).strip()
        return text

    def extract_json_answer(self, text: str) -> str:
        text = self.strip_markdown_fence(text)
        candidates = [text]

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        candidates.extend(line for line in reversed(lines[-8:]) if line.startswith("{") and line.endswith("}"))
        candidates.extend(
            re.findall(r"\{[^{}]*\"answer\"\s*:\s*[^{}]+?\}", text, flags=re.IGNORECASE | re.DOTALL)
        )

        seen = set()
        for candidate in candidates:
            candidate = candidate.strip()
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            try:
                payload = json.loads(candidate)
            except Exception:
                continue
            if isinstance(payload, dict):
                choice = self.normalize_choice(payload.get("answer", ""))
                if choice != "INVALID":
                    return choice

        return "INVALID"

    def extract_boxed_content(self, text: str) -> str:
        """
        Extract the last \\boxed{...} content.
        Supports nested braces such as \\boxed{\\text{D}}.
        """
        text = str(text or "")
        starts = [m.start() for m in re.finditer(r"\\boxed\s*\{", text)]
        if not starts:
            return ""

        contents = []
        for start in starts:
            brace_start = text.find("{", start)
            if brace_start < 0:
                continue

            depth = 0
            chars = []
            for i in range(brace_start, len(text)):
                ch = text[i]
                if ch == "{":
                    depth += 1
                    if depth > 1:
                        chars.append(ch)
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        contents.append("".join(chars).strip())
                        break
                    chars.append(ch)
                else:
                    if depth >= 1:
                        chars.append(ch)

        return contents[-1].strip() if contents else ""

    def normalize_choice(self, text: Any) -> str:
        """
        Convert raw text into one of A/B/C/D if possible.
        Returns "INVALID" otherwise.
        """
        s = str(text or "").strip()
        if not s:
            return "INVALID"

        s = self.strip_markdown_fence(s)
        s = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", s)
        s = s.strip().strip("\"'`")
        s = s.replace("（", "(").replace("）", ")")

        if s.upper() in self.VALID_CHOICES:
            return s.upper()

        choice_class = self.choice_regex_class()
        exact_patterns = [
            rf"^\s*\(?\s*([{choice_class}])\s*\)?\s*[\.\):：-]?\s*$",
            rf"^\s*(?:option|choice)\s*\(?\s*([{choice_class}])\s*\)?\s*$",
        ]
        for pat in exact_patterns:
            m = re.search(pat, s, flags=re.IGNORECASE)
            if m:
                return m.group(1).upper()

        explicit_patterns = [
            rf"(?:final\s+answer|answer|correct\s+answer|the\s+answer|choice|option)\s*(?:is|:|=)?\s*\(?\s*([{choice_class}])\s*\)?\b",
            rf"\b(?:choose|select|pick)\s*\(?\s*([{choice_class}])\s*\)?\b",
            rf"\b\(?\s*([{choice_class}])\s*\)?\s+is\s+(?:the\s+)?correct\b",
        ]
        for pat in explicit_patterns:
            matches = re.findall(pat, s, flags=re.IGNORECASE)
            if matches:
                return matches[-1].upper()

        return "INVALID"

    def _extract_choice_from_lines(self, text: str) -> str:
        """
        Search from the end of the output to avoid picking option labels in the copied question.
        """
        lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
        if not lines:
            return "INVALID"

        for line in reversed(lines[-8:]):
            choice = self.normalize_choice(line)
            if choice != "INVALID":
                return choice

        tail_text = "\n".join(lines[-8:])
        choice = self.normalize_choice(tail_text)
        if choice != "INVALID":
            return choice

        return "INVALID"

    # ============================================================
    # New benchmark-style interfaces for the layered graph pipeline
    # ============================================================

    def get_task_text(self, problem: dict) -> str:
        return str(problem["question"]).strip()

    def get_input_text(self, problem: dict) -> str:
        return self.get_task_text(problem)

    def get_graph_input_text(self, problem: dict) -> str:
        return self.get_task_text(problem)

    def get_problem_id(self, problem: dict):
        if "id" in problem:
            return str(problem["id"])

        subject = str(problem.get("subject", "")).strip()
        local_idx = problem.get("local_idx", None)
        real_idx = problem.get("real_idx", None)

        if subject or local_idx is not None or real_idx is not None:
            return f"{subject}:{local_idx}:{real_idx}"

        if "question" in problem:
            return str(problem["question"])

        return "UNKNOWN_PROBLEM_ID"

    def get_gold_answer(self, problem: dict) -> str:
        raw = problem.get("gold_answer", problem.get("answer", ""))
        choice = self.normalize_choice(raw)
        return choice if choice != "INVALID" else str(raw).strip().upper()

    def parse_prediction(self, raw_output: str) -> str:
        raw_text = self.strip_markdown_fence(str(raw_output or "").strip())
        if not raw_text:
            return "INVALID"

        json_choice = self.extract_json_answer(raw_text)
        if json_choice != "INVALID":
            return json_choice

        special_patterns = [
            r"\[ANSWER\]\s*:\s*(.*)",
            r"\[FINAL_ANSWER\]\s*:\s*(.*)",
            r"\[FINISH\]\s*:\s*(.*)",
            r"final\s+answer\s*[:：]\s*(.*)",
            r"answer\s*[:：]\s*(.*)",
        ]

        for pat in special_patterns:
            matches = re.findall(pat, raw_text, flags=re.IGNORECASE)
            if matches:
                extracted = matches[-1].strip()
                choice = self.normalize_choice(extracted)
                if choice != "INVALID":
                    return choice

        boxed = self.extract_boxed_content(raw_text)
        if boxed:
            choice = self.normalize_choice(boxed)
            if choice != "INVALID":
                return choice

        choice = self._extract_choice_from_lines(raw_text)
        if choice != "INVALID":
            return choice

        # Full-output explicit fallback only.
        # Avoid generic "(A)" matching over full text because the question includes all options.
        choice_class = self.choice_regex_class()
        explicit_patterns = [
            rf"(?:final\s+answer|answer|correct\s+answer|the\s+answer|choice|option)\s*(?:is|:|=)?\s*\(?\s*([{choice_class}])\s*\)?\b",
            rf"\b(?:choose|select|pick)\s*\(?\s*([{choice_class}])\s*\)?\b",
            rf"\b\(?\s*([{choice_class}])\s*\)?\s+is\s+(?:the\s+)?correct\b",
        ]
        for pat in explicit_patterns:
            matches = re.findall(pat, raw_text, flags=re.IGNORECASE)
            if matches:
                return matches[-1].upper()

        return "INVALID"

    def repair_prediction(self, raw_output: str, task_text: str = "") -> str:
        return self.parse_prediction(raw_output)

    def is_correct(self, prediction: Any, gold_answer: Any) -> bool:
        pred = self.normalize_choice(prediction)
        gold = self.normalize_choice(gold_answer)
        return pred != "INVALID" and pred == gold

    def build_generator_prompt(self, task_text: str, final_layer_outputs: List[dict]) -> str:
        return build_multiple_choice_generator_prompt(
            task_text=task_text,
            final_layer_outputs=final_layer_outputs,
            benchmark_name=self.BENCHMARK_DISPLAY_NAME,
            choices=self.choice_letters(),
            task_label="Question",
        )

    # ============================================================
    # Original score interface (kept for compatibility)
    # ============================================================

    def calculate_score(self, expected_output: Any, prediction: Any) -> Tuple[float, Any]:
        pred = self.parse_prediction(str(prediction))
        gold = self.normalize_choice(expected_output)

        if pred == "INVALID" or gold == "INVALID":
            return 0.0, pred

        return (1.0 if pred == gold else 0.0), pred
