import re
import logging
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Callable, List, Optional, Tuple


from dhcg.benchmarks.benchmark import BaseBenchmark
from dhcg.benchmarks.generator_prompts import build_math_generator_prompt
logger = logging.getLogger(__name__)


class GSM8KBenchmark(BaseBenchmark):
    def __init__(self, name: str, file_path: str, log_path: str):
        super().__init__(name, file_path, log_path)

    # ============================================================
    # Basic numeric helpers
    # ============================================================

    def _clean_text(self, text: Any) -> str:
        text = str(text or "").strip()
        text = text.replace("\\$", "$")
        text = text.replace("$", " ")
        text = text.replace(",", "")
        text = text.replace("\\,", "")
        text = text.replace("\\!", "")
        text = text.replace("\\left", "")
        text = text.replace("\\right", "")
        text = text.replace("\\(", " ").replace("\\)", " ")
        text = text.replace("\\[", " ").replace("\\]", " ")
        text = text.replace("{,}", "")
        text = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _to_decimal_string(self, value: Any) -> str:
        """
        Convert a Decimal/Fraction/float-like value to a canonical numeric string.
        Examples:
            5.0 -> "5"
            3.2500 -> "3.25"
        """
        try:
            dec = Decimal(str(value))
        except (InvalidOperation, ValueError):
            return "INVALID"

        if not dec.is_finite():
            return "INVALID"

        dec = dec.normalize()

        # Avoid scientific notation for ordinary benchmark answers.
        s = format(dec, "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        if s == "-0":
            s = "0"
        return s if s else "0"

    def _fraction_to_decimal_string(self, numerator: str, denominator: str) -> str:
        try:
            frac = Fraction(int(numerator), int(denominator))
            if frac.denominator == 1:
                return str(frac.numerator)
            dec = Decimal(frac.numerator) / Decimal(frac.denominator)
            return self._to_decimal_string(dec)
        except Exception:
            return "INVALID"

    def _extract_latex_frac(self, text: str) -> Optional[str]:
        """
        Extract the last LaTeX fraction in text, e.g. \\frac{3}{2}.
        """
        text = self._clean_text(text)
        matches = re.findall(r"\\frac\s*\{\s*([-+]?\d+)\s*\}\s*\{\s*([-+]?\d+)\s*\}", text)
        if matches:
            num, den = matches[-1]
            return self._fraction_to_decimal_string(num, den)
        return None

    def _extract_plain_fraction(self, text: str) -> Optional[str]:
        """
        Extract the last plain fraction in text, e.g. 3/2.
        This is intentionally restricted to integer/integer forms.
        """
        text = self._clean_text(text)
        matches = re.findall(
            r"(?<![\w.])([-+]?\d+)\s*/\s*([-+]?\d+)(?![\w]|(?:\.\d))",
            text,
        )
        if matches:
            num, den = matches[-1]
            return self._fraction_to_decimal_string(num, den)
        return None

    def extract_number(self, text: str) -> Optional[float]:
        """
        Return the last numeric value as a float.
        Prefer parse_prediction()/normalize_numeric_text() for scoring.
        """
        normalized = self.normalize_numeric_text(text)
        if normalized == "INVALID":
            return None
        try:
            return float(normalized)
        except ValueError:
            return None

    def normalize_numeric_text(self, text: Any) -> str:
        """
        Normalize an arbitrary answer string into a canonical number.

        Handles common GSM8K output forms:
            "#### 72"                -> "72"
            "[ANSWER]: n = 5"        -> "5"
            "\\boxed{7}"             -> "7"
            "\\boxed{n = 7}"         -> "7"
            "135^\\circ"             -> "135"
            "$3.25 dollars"          -> "3.25"
            "\\frac{3}{2}"           -> "1.5"
            "3/2"                    -> "1.5"

        Important behavior:
            If multiple numbers appear, use the last meaningful number.
            This avoids parsing "2 + 3 = 5" as 2.
        """
        text = self._clean_text(text)
        if not text:
            return "INVALID"

        # Prefer the right-hand side of simple equations such as n = 5 or answer = 42.
        eq_matches = re.findall(
            r"(?:^|[^A-Za-z0-9_])(?:answer|ans|result|total|n|x|y)?\s*=\s*([-+]?\d+(?:\.\d+)?(?:/\d+)?)",
            text,
            flags=re.IGNORECASE,
        )
        if eq_matches:
            candidate = eq_matches[-1]
            frac = self._extract_plain_fraction(candidate)
            if frac is not None:
                return frac
            return self.normalize_numeric_text(candidate)

        # LaTeX fraction.
        frac = self._extract_latex_frac(text)
        if frac is not None and frac != "INVALID":
            return frac

        # Plain fraction.
        frac = self._extract_plain_fraction(text)
        if frac is not None and frac != "INVALID":
            return frac

        # Remove percent and degree markers after preserving the number.
        text = text.replace("%", " ")
        text = text.replace("\\%", " ")
        text = text.replace("^\\circ", " ")
        text = text.replace("°", " ")

        # Extract the LAST integer/decimal. Supports optional sign and thousands separators
        # after _clean_text has removed commas.
        matches = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
        if not matches:
            return "INVALID"

        raw = matches[-1]
        return self._to_decimal_string(raw)

    def extract_boxed_content(self, text: Any) -> str:
        """
        Extract the last \\boxed{...} content.
        Supports nested braces such as \\boxed{\\frac{3}{2}}.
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

    # ============================================================
    # New benchmark-style interfaces for the new layered graph pipeline
    # ============================================================

    def get_task_text(self, problem: dict) -> str:
        return str(problem["question"]).strip()

    def get_input_text(self, problem: dict) -> str:
        # Interface alias.
        return self.get_task_text(problem)

    def get_graph_input_text(self, problem: dict) -> str:
        # Interface alias.
        return self.get_task_text(problem)

    def get_problem_id(self, problem: dict):
        if "id" in problem:
            return problem["id"]
        if "question" in problem:
            return problem["question"]
        return "UNKNOWN_PROBLEM_ID"

    def get_gold_answer(self, problem: dict) -> str:
        answer = str(problem.get("answer", "")).strip()

        # Official GSM8K format commonly uses: "reasoning #### 72"
        m = re.search(r"####\s*(.+)$", answer)
        if m:
            return self.normalize_numeric_text(m.group(1))

        # Also support simplified jsonl formats: answer = "36"
        return self.normalize_numeric_text(answer)

    def parse_prediction(self, raw_output: str) -> str:
        raw_text = str(raw_output or "").strip()
        if not raw_text:
            return "INVALID"

        # 1) Prefer the last boxed answer in the full output. This handles common
        # generator formats such as "Final Answer:\n$$\n\\boxed{26}\n$$".
        boxed = self.extract_boxed_content(raw_text)
        if boxed:
            normalized_boxed = self.normalize_numeric_text(boxed)
            if normalized_boxed != "INVALID":
                return normalized_boxed

        # 2) Prefer explicit final-answer tags. Use the last tag if multiple exist.
        special_patterns = [
            r"\[ANSWER\][ \t]*:[ \t]*(.*)",
            r"\[FINAL_ANSWER\][ \t]*:[ \t]*(.*)",
            r"\[FINISH\][ \t]*:[ \t]*(.*)",
            r"final answer[ \t]*[:：][ \t]*(.*)",
            r"answer[ \t]*[:：][ \t]*(.*)",
        ]

        working_text = raw_text
        for pat in special_patterns:
            matches = re.findall(pat, working_text, flags=re.IGNORECASE)
            if matches:
                extracted = matches[-1].strip()
                if extracted and self.normalize_numeric_text(extracted) != "INVALID":
                    working_text = extracted
                    break

        # 3) Prefer boxed answer in the selected text.
        boxed = self.extract_boxed_content(working_text)
        if boxed:
            return self.normalize_numeric_text(boxed)

        # 4) Official GSM8K delimiter in model output.
        hash_matches = re.findall(r"####\s*(.+)", working_text)
        if hash_matches:
            normalized_hash = self.normalize_numeric_text(hash_matches[-1])
            if normalized_hash != "INVALID":
                return normalized_hash

        # 5) Last nonempty line is usually the final answer line.
        lines = [line.strip() for line in working_text.splitlines() if line.strip()]
        if lines:
            normalized_last = self.normalize_numeric_text(lines[-1])
            if normalized_last != "INVALID":
                return normalized_last

        # 6) Full fallback: use the last numeric expression in the whole output.
        return self.normalize_numeric_text(working_text)

    def repair_prediction(self, raw_output: str, task_text: str = "") -> str:
        """
        Lightweight deterministic repair hook used by some pipelines.
        """
        return self.parse_prediction(raw_output)

    def is_correct(self, prediction: Any, gold_answer: Any) -> bool:
        pred = self.normalize_numeric_text(prediction)
        gold = self.normalize_numeric_text(gold_answer)

        if pred == "INVALID" or gold == "INVALID":
            return str(prediction).strip() == str(gold_answer).strip()

        try:
            return abs(Decimal(pred) - Decimal(gold)) <= Decimal("1e-6")
        except Exception:
            return pred == gold

    def build_generator_prompt(self, task_text: str, final_layer_outputs: List[dict]) -> str:
        """
        Dataset-specific generator prompt.
        The final line must be easy for parse_prediction() to read.
        """
        return build_math_generator_prompt(
            task_text=task_text,
            final_layer_outputs=final_layer_outputs,
            benchmark_name="GSM8K",
            boxed_answer_format="\\boxed{<number>}",
            answer_guidance="The boxed answer should be a number only, without units.",
        )

    # ============================================================
    # Original score interface (kept for compatibility)
    # ============================================================

    def calculate_score(self, expected_output: Any, prediction: Any) -> Tuple[float, Any]:
        if prediction is None or str(prediction).strip().upper() == "INVALID":
            return 0.0, prediction

        extracted = self.parse_prediction(str(prediction))
        expected = self.normalize_numeric_text(expected_output)

        if extracted == "INVALID" or expected == "INVALID":
            score = 1.0 if str(expected_output).strip() == str(prediction).strip() else 0.0
            return score, prediction

        try:
            exp = Decimal(expected)
            pred = Decimal(extracted)
            return (1.0 if abs(exp - pred) <= Decimal("1e-6") else 0.0), extracted
        except Exception:
            score = 1.0 if str(expected).strip() == str(extracted).strip() else 0.0
            return score, extracted
