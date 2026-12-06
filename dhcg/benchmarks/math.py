# -*- coding: utf-8 -*-

import hashlib
import re
from decimal import Decimal, InvalidOperation, getcontext
from math import isclose, pi, sqrt
from typing import Any, List, Optional, Tuple

from dhcg.benchmarks.benchmark import BaseBenchmark
from dhcg.benchmarks.generator_prompts import build_math_generator_prompt
try:
    from metagpt.logs import logger
except Exception:
    import logging

    logger = logging.getLogger(__name__)

try:
    from sympy import N, simplify
    from sympy.parsing.latex import parse_latex
    from sympy.parsing.sympy_parser import parse_expr
except Exception:
    N = None
    simplify = None
    parse_latex = None
    parse_expr = None


getcontext().prec = 50

AFLOW_FLOAT_ABS_TOL = 1e-3


class MATHBenchmark(BaseBenchmark):
    INVALID = "INVALID"

    def __init__(self, name: str, file_path: str, log_path: str):
        super().__init__(name, file_path, log_path)

    # ============================================================
    # Robust answer extraction
    # ============================================================

    def strip_math_wrappers(self, text: Any) -> str:
        text = str(text or "").strip()

        changed = True
        while changed:
            changed = False
            old = text

            if text.startswith("$$") and text.endswith("$$") and len(text) >= 4:
                text = text[2:-2].strip()

            if text.startswith("$") and text.endswith("$") and len(text) >= 2:
                text = text[1:-1].strip()

            if text.startswith(r"\[") and text.endswith(r"\]"):
                text = text[2:-2].strip()

            if text.startswith(r"\(") and text.endswith(r"\)"):
                text = text[2:-2].strip()

            if text != old:
                changed = True

        return text.strip()

    def extract_last_boxed_content(self, text: Any) -> str:
        """
        Robustly extract the content inside the last \\boxed{...}.
        This supports nested braces, e.g.:
            \\boxed{\\frac{2\\sqrt{2}}{3}}
            \\boxed{\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}}
        """
        text = str(text or "")
        matches = list(re.finditer(r"\\boxed\s*\{", text))
        if not matches:
            return ""

        start = matches[-1].end()
        depth = 1
        i = start

        while i < len(text):
            ch = text[i]

            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i].strip()

            i += 1

        return ""

    def extract_model_answer(self, text: Any) -> str:
        text = str(text or "").strip()
        if not text:
            return self.INVALID

        # 1. Explicit final-answer tags.
        # Prefer explicit tags over earlier boxed intermediate values.
        tag_patterns = [
            r"^\s*\[ANSWER\]\s*:\s*([^\n]+)",
            r"^\s*\[FINAL_ANSWER\]\s*:\s*([^\n]+)",
            r"^\s*\[FINISH\]\s*:\s*([^\n]+)",
            r"^\s*Final\s*Answer\s*:\s*([^\n]+)",
            r"^\s*Final\s*:\s*([^\n]+)",
            r"^\s*Answer\s*:\s*([^\n]+)",
        ]

        for pattern in tag_patterns:
            matches = re.findall(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
            if matches:
                candidate = matches[-1].strip()
                boxed = self.extract_last_boxed_content(candidate)
                if boxed:
                    candidate = boxed
                return self.normalize_answer(candidate)

        # 2. Prefer the last robustly parsed \boxed{...}.
        boxed = self.extract_last_boxed_content(text)
        if boxed:
            return self.normalize_answer(boxed)

        # 3. Last meaningful non-empty line.
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        lines = [
            line for line in lines
            if line not in {"```", "$$", r"\]", r"\)", "---"}
        ]

        if lines:
            candidate = lines[-1].strip()
            boxed = self.extract_last_boxed_content(candidate)
            if boxed:
                candidate = boxed
            return self.normalize_answer(candidate)

        # 4. Last sentence fallback.
        sentence_end_pattern = r"(?<!\d)[.!?]\s+"
        sentences = re.split(sentence_end_pattern, text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if sentences:
            return self.normalize_answer(sentences[-1])

        return self.INVALID

    def extract_answer_from_solution(self, solution: Any) -> str:
        answer = self.extract_model_answer(solution)
        if answer != self.INVALID:
            return answer

        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?%?", str(solution or ""))
        if nums:
            return self.normalize_answer(nums[-1])

        return self.INVALID

    # ============================================================
    # Normalization
    # ============================================================

    def strip_thousands_separators(self, answer: Any) -> str:
        answer = str(answer or "").replace("{,}", ",")

        prev = None
        while prev != answer:
            prev = answer
            answer = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", answer)

        return answer

    def strip_numeric_unit_suffix(self, answer: Any) -> str:
        answer = str(answer or "")
        numeric = (
            r"(?:-?\d+(?:\.\d+)?|"
            r"\\frac\{-?\d+(?:\.\d+)?\}\{-?\d+(?:\.\d+)?\})"
        )
        unit = (
            r"(?:dollars?|cents?|minutes?|seconds?|hours?|days?|"
            r"feet|foot|ft|meters?|metres?|m|miles?|inches?|inch|in|"
            r"centimeters?|centimetres?|cm|"
            r"kilometers?|kilometres?|km|grams?|g|pounds?|ounces?|liters?|litres?|"
            r"square\s*(?:feet|foot|meters?|metres?|miles?|inches?|centimeters?|centimetres?)|"
            r"square(?:feet|foot|meters?|metres?|miles?|inches?|centimeters?|centimetres?|cm)|"
            r"percent)"
        )
        return re.sub(
            rf"^\s*({numeric})\s*{unit}(?:\s*(?:\^|²)\s*\{{?[23]\}}?)?(?:\s*(?:per|/)\s*(?:seconds?|minutes?|hours?))?\s*$",
            r"\1",
            answer,
            flags=re.IGNORECASE,
        )

    def normalize_textual_list_separators(self, answer: Any) -> str:
        answer = str(answer or "")
        next_item = r"(?=-?\d|\\frac|\\sqrt|\\pi)"
        return re.sub(
            rf"(?<=\d|\}})\s*,?\s+and\s+{next_item}",
            ",",
            answer,
            flags=re.IGNORECASE,
        )

    def normalize_latex_fraction_products(self, answer: Any) -> str:
        answer = str(answer or "")
        answer = re.sub(
            r"\\frac\{(-?\d+(?:\.\d+)?)\\pi\}\{(-?\d+(?:\.\d+)?)\}",
            r"\\frac{\1}{\2}\\pi",
            answer,
        )
        answer = re.sub(
            r"\\frac\{\\pi\}\{(-?\d+(?:\.\d+)?)\}",
            r"\\frac{1}{\1}\\pi",
            answer,
        )
        # Put simple pi-over-number forms in the same canonical form as
        # ``\\frac{1}{n}\\pi``.  This is especially common in polar
        # coordinates, where symbolic parsing may be unavailable.
        answer = re.sub(
            r"\\pi/(-?\d+(?:\.\d+)?)",
            r"\\frac{1}{\1}\\pi",
            answer,
        )
        answer = re.sub(
            r"(?<![A-Za-z\\])(-?\d+(?:\.\d+)?)\\pi/(-?\d+(?:\.\d+)?)",
            r"\\frac{\1}{\2}\\pi",
            answer,
        )
        return answer

    def normalize_hendrycks_latex_shorthand(self, answer: Any) -> str:
        """
        MATH/Hendrycks-style cleanup for common answer shorthands.

        Examples:
          \\frac43 -> \\frac{4}{3}
          \\frac9{19} -> \\frac{9}{19}
          \\frac{270}7 -> \\frac{270}{7}
          \\sqrt2 -> \\sqrt{2}
        """
        answer = str(answer or "")

        # Bare numerator with braced denominator.
        answer = re.sub(
            r"\\frac\s*(-?\d+(?:\.\d+)?)\s*\{([^{}]+)\}",
            r"\\frac{\1}{\2}",
            answer,
        )
        # Braced numerator with bare denominator.
        answer = re.sub(
            r"\\frac\s*\{([^{}]+)\}\s*(-?\d+(?:\.\d+)?)",
            r"\\frac{\1}{\2}",
            answer,
        )
        # The common MATH shorthand \frac12, \frac34, etc.
        answer = re.sub(
            r"\\frac\s*(-?\d)\s*(-?\d)(?!\d)",
            r"\\frac{\1}{\2}",
            answer,
        )

        # The original MATH grader also normalizes unbraced square roots.
        answer = re.sub(r"\\sqrt\s*(?!\{)([A-Za-z0-9]+)", r"\\sqrt{\1}", answer)

        return answer

    def normalize_mixed_numbers(self, answer: Any) -> str:
        """Expand conventional mixed-number LaTex into explicit addition.

        MATH-style answers commonly write ``2\\frac{2}{5}`` for
        ``2 + 2/5``.  Without this normalization, a symbolic parser sees
        adjacent terms and interprets them as multiplication.  Restrict the
        rewrite to unsigned proper fractions so ordinary products such as
        ``2\\frac{6}{5}`` are left untouched.
        """
        answer = str(answer or "")

        pattern = re.compile(
            r"(?<![A-Za-z0-9\\])(?P<whole>-?\d+)\s*"
            r"\\frac\{(?P<numerator>\d+)\}\{(?P<denominator>\d+)\}"
        )

        def replace(match: re.Match) -> str:
            whole = match.group("whole")
            numerator = int(match.group("numerator"))
            denominator = int(match.group("denominator"))
            if denominator == 0 or numerator >= denominator:
                return match.group(0)

            operator = "-" if whole.startswith("-") else "+"
            fraction = (
                f"\\frac{{{match.group('numerator')}}}"
                f"{{{match.group('denominator')}}}"
            )
            return f"{whole}{operator}{fraction}"

        return pattern.sub(replace, answer)

    def normalize_answer(self, answer: Any) -> str:
        answer = str(answer or "").strip()
        if not answer:
            return self.INVALID

        answer = self.strip_math_wrappers(answer)

        # If a raw answer itself still contains \boxed{...}, extract it.
        boxed = self.extract_last_boxed_content(answer)
        if boxed:
            answer = boxed.strip()
            answer = self.strip_math_wrappers(answer)

        # Remove trailing punctuation before heavy normalization.
        answer = answer.strip().rstrip(".。")

        # Fix malformed plain numeric gold like "\36" -> "36".
        # This will not affect LaTeX commands like \frac, \sqrt, \begin, etc.
        answer = re.sub(r"^\\(?=-?\d)", "", answer)

        # Remove common wrappers.
        answer = answer.replace("\\$", "")
        answer = answer.replace("$", "")
        answer = answer.replace("\\left", "")
        answer = answer.replace("\\right", "")
        answer = answer.replace("\\!", "")
        answer = answer.replace("\\,", "")
        answer = answer.replace("\\;", "")
        answer = answer.replace("\\:", "")
        answer = answer.replace("\\qquad", "")
        answer = answer.replace("\\quad", "")
        answer = answer.replace("\\displaystyle", "")
        answer = answer.replace("\\dfrac", "\\frac")
        answer = answer.replace("\\tfrac", "\\frac")
        answer = answer.replace("\\%", "%")
        answer = answer.replace("~", "")

        # Models occasionally emit Unicode mathematical glyphs rather than
        # their LaTex equivalents.  Normalize them before the standard LaTex
        # shorthand and symbolic-equivalence paths run.
        answer = answer.replace("√", r"\sqrt")
        answer = answer.replace("π", r"\pi")

        # Canonicalize a leading minus on a simple fraction so it can use the
        # exact Decimal fraction path below: -\\frac{1}{3} -> \\frac{-1}{3}.
        answer = re.sub(
            r"^-\\frac\{(\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}",
            r"\\frac{-\1}{\2}",
            answer,
        )

        # Remove display wrappers that may survive.
        answer = answer.replace(r"\[", "")
        answer = answer.replace(r"\]", "")
        answer = answer.replace(r"\(", "")
        answer = answer.replace(r"\)", "")

        answer = re.sub(
            r"^(therefore,?|so,?|hence,?|thus,?|answer:?|finalanswer:?|final answer:?|theansweris|the answer is)\s*",
            "",
            answer,
            flags=re.IGNORECASE,
        )

        # Convert text wrappers.
        answer = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", answer)
        answer = re.sub(r"\\textbf\s*\{([^{}]*)\}", r"\1", answer)
        answer = re.sub(r"\\mathrm\s*\{([^{}]*)\}", r"\1", answer)
        answer = re.sub(r"\\operatorname\s*\{([^{}]*)\}", r"\1", answer)
        answer = re.sub(r"\\mbox\s*\{([^{}]*)\}", r"\1", answer)
        answer = self.normalize_textual_list_separators(answer)
        answer = self.normalize_hendrycks_latex_shorthand(answer)
        answer = self.normalize_mixed_numbers(answer)
        answer = self.normalize_latex_fraction_products(answer)
        answer = re.sub(r"_\{\s*([^{}]+?)\s*\}", r"_\1", answer)
        answer = self.strip_numeric_unit_suffix(answer)

        # Remove only true thousands separators, preserving tuple/list commas.
        answer = self.strip_thousands_separators(answer)

        # Normalize degree symbols.
        answer = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "", answer)
        answer = answer.replace("\\circ", "")
        answer = answer.replace("°", "")
        answer = re.sub(r"(?i)(degrees?|degree)$", "", answer)

        # Remove spaces in math expressions.
        answer = re.sub(r"\s+", "", answer.strip())
        # Some extracted answers contain stray LaTeX spacing backslashes before
        # numbers, e.g. ",\ 3" becoming ",\3" after whitespace cleanup.
        answer = re.sub(r"(?<=[,(])\\(?=-?\d)", "", answer)
        answer = self.strip_numeric_unit_suffix(answer)
        # Grade answers in MATH-500 occur in both LaTeX-ordinal and plain-text
        # forms, e.g. ``12^{\text{th}} \text{ grade}`` and ``12th grade``.
        # At this point text wrappers and whitespace have already been removed.
        answer = re.sub(
            r"^(-?\d+)(?:(?:\^\{?(?:st|nd|rd|th)\}?)|(?:st|nd|rd|th))(?:grade)?$",
            r"\1",
            answer,
            flags=re.IGNORECASE,
        )
        answer = answer.rstrip(".。")

        if not answer:
            return self.INVALID

        # Normalize simple decimals/integers.
        if re.fullmatch(r"-?\d+(?:\.\d+)?", answer):
            try:
                value = float(answer)
                if value.is_integer():
                    return str(int(value))
                return str(value)
            except Exception:
                return answer

        # Normalize simple text.
        if re.fullmatch(r"[A-Za-z]+", answer):
            return answer.lower()

        return answer

    # ============================================================
    # Scoring
    # ============================================================

    def calculate_score(self, expected_output: Any, prediction: Any) -> Tuple[float, str]:
        expected_answer = self.extract_model_answer(expected_output)
        predicted_answer = self.extract_model_answer(prediction)

        score = 1.0 if self.math_equal(predicted_answer, expected_answer) else 0.0
        return score, predicted_answer

    def math_equal(self, prediction: Any, reference: Any) -> bool:
        prediction = self.normalize_answer(prediction)
        reference = self.normalize_answer(reference)

        if prediction == self.INVALID or reference == self.INVALID:
            return False

        if str(prediction) == str(reference):
            return True

        if self.choice_equal(prediction, reference):
            return True

        pred_rhs = self.extract_assignment_rhs(prediction)
        ref_rhs = self.extract_assignment_rhs(reference)
        if pred_rhs is not None and ref_rhs is None:
            return self.math_equal(pred_rhs, reference)
        if ref_rhs is not None and pred_rhs is None:
            return self.math_equal(prediction, ref_rhs)

        pred_membership_rhs = self.extract_membership_rhs(prediction)
        ref_membership_rhs = self.extract_membership_rhs(reference)
        if pred_membership_rhs is not None and ref_membership_rhs is None:
            return self.math_equal(pred_membership_rhs, reference)
        if ref_membership_rhs is not None and pred_membership_rhs is None:
            return self.math_equal(prediction, ref_membership_rhs)

        if self.percent_display_equal(prediction, reference):
            return True

        if self.plus_minus_equal(prediction, reference):
            return True

        if self.ordered_delimited_sequence_equal(prediction, reference):
            return True

        if self.bare_comma_list_equal(prediction, reference):
            return True

        # Matrix/vector equivalence.
        try:
            pred_matrix = self.parse_matrix_entries(prediction)
            ref_matrix = self.parse_matrix_entries(reference)
            if pred_matrix is not None or ref_matrix is not None:
                return self.matrix_equal(pred_matrix, ref_matrix)
        except Exception:
            pass

        # Numeric equivalence with a small absolute tolerance.  This preserves
        # compatibility with rounded decimal answers used by the current runs.
        try:
            prediction_num = self.parse_digits(prediction)
            reference_num = self.parse_digits(reference)
            if prediction_num is not None and reference_num is not None:
                return isclose(
                    float(prediction_num),
                    float(reference_num),
                    abs_tol=AFLOW_FLOAT_ABS_TOL,
                )
        except Exception:
            pass

        # Evaluate a deliberately small, safe subset of numerical expressions
        # even when SymPy is not installed.  This keeps tolerance-based scoring
        # consistent for answers such as ``37.7`` versus ``12\pi``.
        try:
            prediction_value = self.parse_numeric_expression(prediction)
            reference_value = self.parse_numeric_expression(reference)
            if prediction_value is not None and reference_value is not None:
                return isclose(
                    prediction_value,
                    reference_value,
                    abs_tol=AFLOW_FLOAT_ABS_TOL,
                )
        except Exception:
            pass

        # Symbolic equivalence.
        try:
            return self.symbolic_equal(prediction, reference)
        except Exception:
            pass

        return False

    def is_digit(self, num: Any) -> bool:
        return self.parse_digits(num) is not None

    def extract_pure_choice_letter(self, text: Any) -> Optional[str]:
        text = self.normalize_answer(text)
        match = re.fullmatch(r"\(?([A-Fa-f])\)?", text)
        if not match:
            return None
        return match.group(1).upper()

    def has_choice_marker(self, text: Any) -> bool:
        text = self.normalize_answer(text)
        return re.search(r"\([A-Fa-f]\)", text) is not None

    def choice_equal(self, prediction: Any, reference: Any) -> bool:
        if not (self.has_choice_marker(prediction) or self.has_choice_marker(reference)):
            return False

        pred_pure = self.extract_pure_choice_letter(prediction)
        ref_pure = self.extract_pure_choice_letter(reference)

        if pred_pure and ref_pure:
            return pred_pure == ref_pure

        if ref_pure:
            # Some generators box the selected option together with its literal
            # equation or option name, e.g. ``(B)\\ 3(1+r/10)^x=7`` or
            # ``(C) Plane``.  Accept those structured formats, but never infer
            # a choice merely from a leading letter: ``B is incorrect`` and
            # ``Because ...`` must not count as option B.
            pred_text = self.normalize_answer(prediction)
            match = re.match(r"^\(([A-Fa-f])\)(?=\\|[0-9(]|[A-Z])", pred_text)
            return bool(match and match.group(1).upper() == ref_pure)

        if pred_pure:
            ref_text = self.normalize_answer(reference)
            match = re.match(r"^\(([A-Fa-f])\)(?=\\|[0-9(]|[A-Z])", ref_text)
            return bool(match and match.group(1).upper() == pred_pure)

        return False

    def extract_assignment_rhs(self, text: Any) -> Optional[str]:
        """Return the right-hand side of a standalone mathematical equation.

        Models often box an answer together with the expression it evaluates,
        such as ``f(2015,2)=1`` or ``AF^2+BF^2+CF^2=3R^2``.  This accepts that
        presentation only when there is exactly one equality sign; inequalities
        and chained equations remain ordinary expressions.
        """
        text = self.normalize_answer(text)
        if text == self.INVALID:
            return None

        match = re.fullmatch(r"([^=<>]+)=([^=<>]+)", text)
        if not match:
            return None

        lhs = match.group(1).strip()
        rhs = self.normalize_answer(match.group(2))
        if not lhs:
            return None
        return None if rhs == self.INVALID else rhs

    # Kept as a compatibility alias for callers outside this module.
    def extract_simple_assignment_rhs(self, text: Any) -> Optional[str]:
        return self.extract_assignment_rhs(text)

    def extract_membership_rhs(self, text: Any) -> Optional[str]:
        text = self.normalize_answer(text)
        if text == self.INVALID:
            return None

        match = re.fullmatch(r"(?:\\?[A-Za-z]+)\\in(.+)", text)
        if not match:
            return None

        rhs = self.normalize_answer(match.group(1))
        return None if rhs == self.INVALID else rhs

    def parse_digits(self, num: Any) -> Optional[Decimal]:
        num = self.normalize_answer(num)
        if num == self.INVALID:
            return None

        num = self.strip_thousands_separators(num).strip()

        is_percent = num.endswith("%")
        if is_percent:
            num = num[:-1]
            if num.endswith("\\"):
                num = num[:-1]

        # \frac{3}{4}
        m = re.fullmatch(
            r"\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}",
            num,
        )
        if m:
            denominator = Decimal(m.group(2))
            if denominator == 0:
                return None
            value = Decimal(m.group(1)) / denominator
            return value / Decimal(100) if is_percent else value

        # 3/4
        m = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", num)
        if m:
            denominator = Decimal(m.group(2))
            if denominator == 0:
                return None
            value = Decimal(m.group(1)) / denominator
            return value / Decimal(100) if is_percent else value

        try:
            value = Decimal(num)
            return value / Decimal(100) if is_percent else value
        except (InvalidOperation, ValueError):
            return None

    def percent_display_equal(self, prediction: Any, reference: Any) -> bool:
        prediction = self.normalize_answer(prediction)
        reference = self.normalize_answer(reference)

        pred_is_percent = str(prediction).endswith("%")
        ref_is_percent = str(reference).endswith("%")
        if pred_is_percent == ref_is_percent:
            return False

        pred_value = str(prediction)[:-1] if pred_is_percent else str(prediction)
        ref_value = str(reference)[:-1] if ref_is_percent else str(reference)

        pred_num = self.parse_digits(pred_value)
        ref_num = self.parse_digits(ref_value)
        if pred_num is None or ref_num is None:
            return False

        return isclose(float(pred_num), float(ref_num), abs_tol=AFLOW_FLOAT_ABS_TOL)

    def split_top_level_commas(self, text: Any) -> Optional[List[str]]:
        text = self.normalize_answer(text)
        if text == self.INVALID:
            return None

        return self._split_top_level_commas(text)

    def _split_top_level_commas(self, text: str) -> Optional[List[str]]:
        """Split an already-normalized expression on top-level commas."""

        parts = []
        start = 0
        depth = 0

        for i, ch in enumerate(text):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                part = text[start:i].strip()
                if not part:
                    return None
                parts.append(part)
                start = i + 1

        if not parts:
            return None

        last = text[start:].strip()
        if not last:
            return None
        parts.append(last)

        return parts

    def unwrap_outer_delimiters(self, text: Any) -> Optional[Tuple[str, str]]:
        """Return a single balanced outer delimiter pair, if present."""
        text = self.normalize_answer(text)
        if text == self.INVALID or len(text) < 2:
            return None

        pairs = {"(": ")", "[": "]"}
        opener = text[0]
        closer = pairs.get(opener)
        if closer is None or text[-1] != closer:
            return None

        depth = 0
        for index, char in enumerate(text):
            if char == opener:
                depth += 1
            elif char == closer:
                depth -= 1
                # The initial pair must close only at the final character.
                if depth == 0 and index != len(text) - 1:
                    return None
                if depth < 0:
                    return None

        if depth != 0:
            return None
        return opener, text[1:-1]

    def ordered_delimited_sequence_equal(self, prediction: Any, reference: Any) -> bool:
        """Compare tuples/lists elementwise while preserving their order.

        This covers coordinate pairs such as ``(1.5,-13)`` and polar forms
        such as ``(3,\\pi/2)``.  It deliberately does not treat braces as
        ordered because braces conventionally denote sets.
        """
        pred = self.unwrap_outer_delimiters(prediction)
        ref = self.unwrap_outer_delimiters(reference)
        if pred is None or ref is None or pred[0] != ref[0]:
            return False

        pred_parts = self._split_top_level_commas(pred[1])
        ref_parts = self._split_top_level_commas(ref[1])
        if not pred_parts or not ref_parts or len(pred_parts) != len(ref_parts):
            return False

        return all(
            self.math_equal(pred_part, ref_part)
            for pred_part, ref_part in zip(pred_parts, ref_parts)
        )

    def bare_comma_list_equal(self, prediction: Any, reference: Any) -> bool:
        pred_parts = self.split_top_level_commas(prediction)
        ref_parts = self.split_top_level_commas(reference)
        if not pred_parts or not ref_parts or len(pred_parts) != len(ref_parts):
            return False

        def match_all(i: int, remaining: List[str]) -> bool:
            if i == len(pred_parts):
                return not remaining

            for j, candidate in enumerate(remaining):
                if self.math_equal(pred_parts[i], candidate):
                    if match_all(i + 1, remaining[:j] + remaining[j + 1:]):
                        return True

            return False

        return match_all(0, ref_parts)

    def expand_plus_minus(self, text: Any) -> Optional[List[str]]:
        text = self.normalize_answer(text)
        if text == self.INVALID or text.count(r"\pm") != 1:
            return None

        left, right = text.split(r"\pm", 1)
        if not left or not right:
            return None

        return [
            self.normalize_answer(f"{left}+{right}"),
            self.normalize_answer(f"{left}-{right}"),
        ]

    def plus_minus_equal(self, prediction: Any, reference: Any) -> bool:
        pred_parts = self.split_top_level_commas(prediction)
        ref_parts = self.split_top_level_commas(reference)
        pred_pm = self.expand_plus_minus(prediction)
        ref_pm = self.expand_plus_minus(reference)

        if pred_pm and ref_parts:
            return self.comma_parts_equal(pred_pm, ref_parts)
        if ref_pm and pred_parts:
            return self.comma_parts_equal(pred_parts, ref_pm)
        if pred_pm and ref_pm:
            return self.comma_parts_equal(pred_pm, ref_pm)

        return False

    def comma_parts_equal(self, pred_parts: List[str], ref_parts: List[str]) -> bool:
        if len(pred_parts) != len(ref_parts):
            return False

        def match_all(i: int, remaining: List[str]) -> bool:
            if i == len(pred_parts):
                return not remaining

            for j, candidate in enumerate(remaining):
                if self.math_equal(pred_parts[i], candidate):
                    if match_all(i + 1, remaining[:j] + remaining[j + 1:]):
                        return True

            return False

        return match_all(0, ref_parts)

    # ============================================================
    # Matrix / vector support
    # ============================================================

    def parse_matrix_entries(self, text: Any) -> Optional[List[List[str]]]:
        text = self.normalize_answer(text)

        pattern = r"\\begin\{([pbvBV]?matrix)\}(.*?)\\end\{\1\}"
        m = re.search(pattern, text, flags=re.DOTALL)
        if not m:
            return None

        body = m.group(2).strip()
        if not body:
            return None

        rows = re.split(r"\\\\", body)
        matrix = []

        for row in rows:
            row = row.strip()
            if not row:
                continue
            entries = [x.strip() for x in row.split("&")]
            entries = [x for x in entries if x]
            if entries:
                matrix.append(entries)

        return matrix if matrix else None

    def matrix_equal(
        self,
        pred_matrix: Optional[List[List[str]]],
        ref_matrix: Optional[List[List[str]]],
    ) -> bool:
        if pred_matrix is None or ref_matrix is None:
            return False

        if len(pred_matrix) != len(ref_matrix):
            return False

        for pred_row, ref_row in zip(pred_matrix, ref_matrix):
            if len(pred_row) != len(ref_row):
                return False

            for pred_entry, ref_entry in zip(pred_row, ref_row):
                if not self.math_equal(pred_entry, ref_entry):
                    return False

        return True

    # ============================================================
    # Symbolic equivalence
    # ============================================================

    def latex_to_sympy_string(self, s: Any) -> str:
        s = self.normalize_answer(s)

        s = s.replace("\\cdot", "*")
        s = s.replace("\\times", "*")
        s = s.replace("\\pi", "pi")
        s = s.replace("\\infty", "oo")

        # Convert \sqrt{...}; repeat to handle nested simple cases.
        prev = None
        while prev != s:
            prev = s
            s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)

        # Convert \frac{...}{...}; after sqrt conversion, most common nested cases work.
        prev = None
        while prev != s:
            prev = s
            s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)

        # Powers.
        s = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", s)
        s = s.replace("^", "**")

        # Remaining simple braces become parentheses.
        s = s.replace("{", "(").replace("}", ")")

        # Insert common implicit multiplication:
        # 2sqrt(2) -> 2*sqrt(2), 2x -> 2*x, )( -> )*(
        s = re.sub(r"(?<=\d)(?=sqrt\()", "*", s)
        s = re.sub(r"(?<=\d)(?=[A-Za-z])", "*", s)
        s = re.sub(r"(?<=\))(?=\()", "*", s)
        s = re.sub(r"(?<=\))(?=[A-Za-z])", "*", s)
        s = re.sub(r"(?<=\d)(?=\()", "*", s)
        s = re.sub(r"(?<=\))(?=\d)", "*", s)

        return s

    def parse_numeric_expression(self, value: Any) -> Optional[float]:
        """Evaluate a simple numeric LaTex expression without SymPy.

        Only literals, arithmetic operators, parentheses, ``pi``, and
        ``sqrt`` are accepted.  This is intentionally not a general-purpose
        expression evaluator; it exists to provide stable numeric tolerance
        handling across environments with and without SymPy.
        """
        expression = self.latex_to_sympy_string(value)
        if not expression:
            return None

        # Remove all permitted tokens.  Anything left (variables, indexing,
        # attributes, quotes, and so on) makes the expression ineligible.
        remainder = re.sub(r"pi|sqrt|[0-9eE+\-*/().\s]", "", expression)
        if remainder:
            return None

        try:
            result = eval(
                expression,
                {"__builtins__": {}},
                {"pi": pi, "sqrt": sqrt},
            )
        except (ArithmeticError, SyntaxError, TypeError, ValueError, NameError):
            return None

        if not isinstance(result, (int, float)):
            return None
        return float(result)

    def symbolic_equal(self, a: Any, b: Any) -> bool:
        if simplify is None or N is None:
            return False

        def _parse(s: Any):
            s = self.normalize_answer(s)

            value = self.parse_digits(s)
            if value is not None:
                return value

            # Try LaTeX parser first.
            if parse_latex is not None:
                try:
                    return parse_latex(s)
                except Exception:
                    pass

            # Try raw sympy parser.
            if parse_expr is not None:
                try:
                    return parse_expr(s)
                except Exception:
                    pass

            # Try converted LaTeX-like string.
            if parse_expr is not None:
                try:
                    converted = self.latex_to_sympy_string(s)
                    return parse_expr(converted)
                except Exception:
                    pass

            return s

        a_parsed = _parse(a)
        b_parsed = _parse(b)

        try:
            if simplify(a_parsed - b_parsed) == 0:
                return True
        except Exception:
            pass

        try:
            if isclose(
                float(N(a_parsed)),
                float(N(b_parsed)),
                abs_tol=AFLOW_FLOAT_ABS_TOL,
            ):
                return True
        except Exception:
            pass

        return False

    # ============================================================
    # Interfaces for layered graph pipeline
    # ============================================================

    def get_task_text(self, problem: dict) -> str:
        return str(problem["problem"]).strip()

    def get_input_text(self, problem: dict) -> str:
        return self.get_task_text(problem)

    def get_graph_input_text(self, problem: dict) -> str:
        return self.get_task_text(problem)

    def get_problem_id(self, problem: dict) -> str:
        if "id" in problem:
            return str(problem["id"])

        raw = str(problem.get("problem", "UNKNOWN_PROBLEM"))
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def get_gold_answer(self, problem: dict) -> str:
        """
        Prefer explicit answer if available.
        Important:
        - answer="\\36" -> "36"
        - answer="\\boxed{...}" -> inside boxed
        - answer="\\[ ... \\boxed{...} ... \\]" -> inside boxed
        """
        if "answer" in problem and str(problem.get("answer", "")).strip():
            answer = self.extract_model_answer(problem["answer"])
            if answer != self.INVALID:
                return answer
            return self.normalize_answer(problem["answer"])

        return self.extract_answer_from_solution(problem.get("solution", ""))

    def parse_prediction(self, raw_output: str) -> str:
        return self.extract_model_answer(raw_output)

    def is_correct(self, prediction: Any, gold_answer: Any) -> bool:
        return self.math_equal(prediction, gold_answer)

    def repair_prediction(self, raw_output: str, task_text: str = "") -> str:
        prediction = self.parse_prediction(raw_output)
        if prediction != self.INVALID:
            return prediction

        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?%?", str(raw_output or ""))
        if nums:
            return self.normalize_answer(nums[-1])

        return self.INVALID

    # ============================================================
    # Dataset-specific final generator prompt
    # ============================================================

    def build_generator_prompt(self, task_text: str, final_layer_outputs: List[dict]) -> str:
        return build_math_generator_prompt(
            task_text=task_text,
            final_layer_outputs=final_layer_outputs,
            benchmark_name="MATH",
            boxed_answer_format="\\boxed{<final answer>}",
            answer_guidance=(
                "The boxed answer should answer exactly what the problem asks, "
                "not an intermediate value."
            ),
            outputs_label="Final-layer outputs",
        )
