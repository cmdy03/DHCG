import json
import re
import hashlib
import logging
from typing import Any, Callable, List, Optional, Tuple


from dhcg.benchmarks.benchmark import BaseBenchmark
from dhcg.benchmarks.generator_prompts import build_multiple_choice_generator_prompt
logger = logging.getLogger(__name__)


class GPQABenchmark(BaseBenchmark):
    def __init__(self, name: str, file_path: str, log_path: str):
        super().__init__(name, file_path, log_path)

    # ============================================================
    # Basic helpers
    # ============================================================

    VALID_CHOICES = {"A", "B", "C", "D"}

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
        text = str(text or "").strip()
        if not text:
            return "INVALID"

        text = self.strip_markdown_fence(text)
        text = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", text)
        text = text.strip().strip("\"'`")
        text = text.replace("（", "(").replace("）", ")")

        # Direct gold format: "A", "B", "C", "D"
        if text.upper() in self.VALID_CHOICES:
            return text.upper()

        exact_patterns = [
            r"^\s*\(?\s*([A-Da-d])\s*\)?\s*[\.\):：-]?\s*$",
            r"^\s*(?:option|choice)\s*\(?\s*([A-Da-d])\s*\)?\s*$",
        ]
        for pat in exact_patterns:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                return m.group(1).upper()

        explicit_patterns = [
            r"(?:final\s+answer|answer|correct\s+answer|the\s+answer|choice|option)\s*(?:is|:|=)?\s*\(?\s*([A-Da-d])\s*\)?\b",
            r"\b(?:choose|select|pick)\s*\(?\s*([A-Da-d])\s*\)?\b",
            r"\b\(?\s*([A-Da-d])\s*\)?\s+is\s+(?:the\s+)?correct\b",
        ]

        for pat in explicit_patterns:
            matches = re.findall(pat, text, flags=re.IGNORECASE)
            if matches:
                return matches[-1].upper()

        return "INVALID"

    def _extract_choice_from_lines(self, text: str) -> str:
        """
        Search near the end of the output to avoid picking option labels from a copied question.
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
    # New benchmark-style interfaces for layered graph pipeline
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

        raw = str(problem.get("question", "UNKNOWN_GPQA_PROBLEM"))
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def get_gold_answer(self, problem: dict) -> str:
        return self.normalize_choice(problem.get("gold_answer", ""))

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

        # Full-output explicit fallback only. Do not use generic "(A)" / "A"
        # matching over full text because GPQA questions include all options.
        explicit_patterns = [
            r"(?:final\s+answer|answer|correct\s+answer|the\s+answer|choice|option)\s*(?:is|:|=)?\s*\(?\s*([A-Da-d])\s*\)?\b",
            r"\b(?:choose|select|pick)\s*\(?\s*([A-Da-d])\s*\)?\b",
            r"\b\(?\s*([A-Da-d])\s*\)?\s+is\s+(?:the\s+)?correct\b",
        ]

        for pat in explicit_patterns:
            matches = re.findall(pat, raw_text, flags=re.IGNORECASE)
            if matches:
                return matches[-1].upper()

        return "INVALID"

    def is_correct(self, prediction: Any, gold_answer: Any) -> bool:
        pred = self.normalize_choice(prediction)
        gold = self.normalize_choice(gold_answer)
        return pred != "INVALID" and pred == gold

    # ============================================================
    # Dataset-specific final generator prompt
    # ============================================================

    def build_generator_prompt(self, task_text: str, final_layer_outputs: List[dict]) -> str:
        return build_multiple_choice_generator_prompt(
            task_text=task_text,
            final_layer_outputs=final_layer_outputs,
            benchmark_name="GPQA",
            choices=sorted(self.VALID_CHOICES),
            task_label="Question",
        )

    # ============================================================
    # Score interface
    # ============================================================

    def calculate_score(self, expected_output: Any, prediction: Any) -> Tuple[float, Any]:
        pred = self.normalize_choice(prediction)
        gold = self.normalize_choice(expected_output)
        score = 1.0 if pred == gold and pred in ["A", "B", "C", "D"] else 0.0
        return score, pred


    def repair_prediction(self, raw_output: str, task_text: str) -> str:
        """
        Benchmark-specific deterministic repair.
        Do not call model again.
        Only map option text or common answer forms to A/B/C/D.
        """
        pred = self.normalize_choice(raw_output)
        if pred in ["A", "B", "C", "D"]:
            return pred

        option_map = self.extract_option_map(task_text)
        raw_lower = str(raw_output or "").lower()

        for letter, option_text in option_map.items():
            if option_text and option_text.lower() in raw_lower:
                return letter

        return "INVALID"
    def extract_option_map(self, question: str) -> dict:
        text = str(question or "")

        pattern = r"\(([A-D])\)\s*(.*?)(?=\s*\([A-D]\)|$)"
        matches = re.findall(pattern, text, flags=re.DOTALL)

        option_map = {}
        for letter, content in matches:
            content = content.strip()
            content = re.sub(r"\s+", " ", content)
            option_map[letter.upper()] = content

        return option_map
