import re
import signal
import threading
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Callable, List, Optional, Tuple


from dhcg.benchmarks.benchmark import BaseBenchmark
from dhcg.benchmarks.generator_prompts import build_math_generator_prompt
try:
    from metagpt.logs import logger
except Exception:
    import logging

    logger = logging.getLogger(__name__)


# ============================================================
# Optional SymPy support for symbolic answer equivalence
# ============================================================

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        parse_expr,
        standard_transformations,
        implicit_multiplication_application,
        convert_xor,
    )

    _HAS_SYMPY = True
    _SYMPY_TRANSFORMS = standard_transformations + (
        implicit_multiplication_application,
        convert_xor,
    )
except Exception:
    sp = None
    parse_expr = None
    _HAS_SYMPY = False
    _SYMPY_TRANSFORMS = None


class DeepMathBenchmark(BaseBenchmark):
    def __init__(self, name: str, file_path: str, log_path: str):
        super().__init__(name, file_path, log_path)

    # ============================================================
    # Basic text / answer normalization helpers
    # ============================================================

    _BOOL_TRUE = {"yes", "true"}
    _BOOL_FALSE = {"no", "false"}
    _LETTER_BOOL = {"a": True, "b": False}

    def _question_requests_true_false(self, question: Any) -> bool:
        text = str(question or "").lower()
        text = re.sub(r"\s+", " ", text)
        return bool(
            re.search(r"\btrue\s+or\s+false\b", text)
            or re.search(r"\bfalse\s+or\s+true\b", text)
            or re.search(r"\banswer\s+(?:with\s+)?[\"']?true[\"']?\s+or\s+[\"']?false[\"']?", text)
        )

    def _normalize_bool_text(self, text: Any) -> str:
        text = str(text or "").strip()
        if not text:
            return "INVALID"

        boxed = self.extract_boxed_content(text)
        if boxed:
            return self._normalize_bool_text(boxed)

        text = self._clean_text(text)
        text = self._strip_trailing_punctuation(text)
        text = text.strip().strip("\"'`").strip()

        prefix_patterns = [
            r"^(?:the\s+)?(?:final\s+)?(?:answer|result|value)\s*(?:is|=|:|：)\s*",
            r"^\[?(?:answer|final_answer|finish)\]?\s*(?:=|:|：)\s*",
        ]
        for pat in prefix_patterns:
            text = re.sub(pat, "", text, flags=re.IGNORECASE).strip()

        text = text.strip().strip("\"'`").strip()
        lowered = text.lower()

        if lowered in self._BOOL_TRUE:
            return "true" if lowered == "true" else "yes"
        if lowered in self._BOOL_FALSE:
            return "false" if lowered == "false" else "no"

        leading = re.match(r"^(yes|no|true|false)\b(?:\s+|[,;:，。：-]\s*).+", lowered)
        if leading:
            token = leading.group(1)
            if token in self._BOOL_TRUE:
                return "true" if token == "true" else "yes"
            if token in self._BOOL_FALSE:
                return "false" if token == "false" else "no"

        return "INVALID"

    def _bool_value(self, normalized: Any) -> Optional[bool]:
        text = str(normalized or "").strip().lower()
        if text in self._BOOL_TRUE:
            return True
        if text in self._BOOL_FALSE:
            return False
        return None

    def _letter_bool_value(self, normalized: Any) -> Optional[bool]:
        return self._LETTER_BOOL.get(str(normalized or "").strip().lower())

    def _answers_equivalent(self, pred: Any, gold: Any) -> bool:
        pred = str(pred or "").strip()
        gold = str(gold or "").strip()

        if pred == gold:
            return True

        if self._canonicalize_simple_products(pred) == self._canonicalize_simple_products(gold):
            return True

        if self._canonicalize_simple_fraction_string(pred) == self._canonicalize_simple_fraction_string(gold):
            return True

        if self._canonicalize_half_power_sqrt_string(pred) == self._canonicalize_half_power_sqrt_string(gold):
            return True

        pred_bool = self._bool_value(pred)
        gold_bool = self._bool_value(gold)
        if pred_bool is not None and gold_bool is not None:
            return pred_bool == gold_bool

        # Some DeepMath true/false rows encode gold as A=True, B=False.
        # get_gold_answer() rewrites those when the task explicitly asks true/false;
        # this branch also accepts a model that answers A/B for such normalized gold.
        if gold_bool is not None:
            pred_letter_bool = self._letter_bool_value(pred)
            if pred_letter_bool is not None:
                return pred_letter_bool == gold_bool

        return False

    def _canonicalize_simple_products(self, text: Any) -> str:
        text = re.sub(r"\s+", "", str(text or "").strip().lower())

        def normalize_paren(match):
            inner = match.group(1)
            if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*(?:\*[a-zA-Z_][a-zA-Z0-9_]*)+", inner):
                return "(" + "*".join(sorted(inner.split("*"))) + ")"
            return match.group(0)

        return re.sub(r"\(([^()]+)\)", normalize_paren, text)

    def _canonicalize_simple_fraction_string(self, text: Any) -> str:
        """
        Conservative fallback canonicalization for already-extracted answers.

        This only removes redundant parentheses around simple atoms in slash
        fractions, so forms like "pi/3", "(pi)/(3)", "x/4", "(x)/(4)",
        "(-a)/b", and "-(a)/(b)" compare equal without requiring SymPy.
        """
        s = self._latex_to_sympy_text(text)
        s = re.sub(r"\s+", "", str(s or "").strip().lower())
        s = s.replace("\\pi", "pi").replace("\\infty", "oo")

        atom = r"(?:[-+]?[a-zA-Z_][a-zA-Z0-9_]*|[-+]?\d+(?:\.\d+)?|pi|oo)"
        paren_atom = re.compile(r"\((" + atom + r")\)")

        prev = None
        while prev != s:
            prev = s
            s = paren_atom.sub(r"\1", s)

        return s

    def _canonicalize_half_power_sqrt_string(self, text: Any) -> str:
        """
        Conservative equivalence for simple square-root forms.

        This intentionally handles only atomic radicands, so expressions like
        e^{1/2}, E**(1/2), sqrt(e), and \\sqrt{e} compare equal without opening
        broad symbolic substring matching.
        """
        s = self._latex_to_sympy_text(text)
        s = re.sub(r"\s+", "", str(s or "").strip().lower())
        s = s.replace("\\pi", "pi").replace("\\infty", "oo")

        atom = r"(?:e|pi|oo|[a-zA-Z_][a-zA-Z0-9_]*|[-+]?\d+(?:\.\d+)?)"

        s = re.sub(r"\*\*\(?0\.5\)?", "**(1/2)", s)
        s = re.sub(r"sqrt\((" + atom + r")\)", r"\1**(1/2)", s)

        return s

    def _clean_text(self, text: Any) -> str:
        text = str(text or "").strip()

        # Common LaTeX/display wrappers
        text = text.replace("\\$", "$")
        text = text.replace("$", " ")
        text = text.replace("\\(", " ").replace("\\)", " ")
        text = text.replace("\\[", " ").replace("\\]", " ")
        text = text.replace("\\left", "")
        text = text.replace("\\right", "")

        # Common LaTeX spacing
        text = text.replace("\\,", "")
        text = text.replace("\\!", "")
        text = text.replace("\\;", "")
        text = text.replace("\\:", "")

        # Normalize fraction commands
        text = text.replace("\\dfrac", "\\frac")
        text = text.replace("\\tfrac", "\\frac")

        # Remove only thousands separators like 1,000 or 12,345
        text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)

        # Text/math wrappers
        text = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", text)
        text = re.sub(r"\\mathrm\s*\{([^{}]*)\}", r"\1", text)
        text = re.sub(r"\\operatorname\s*\{([^{}]*)\}", r"\1", text)

        # Unicode normalization
        text = text.replace("−", "-")
        text = text.replace("–", "-")
        text = text.replace("—", "-")
        text = text.replace("π", "\\pi")
        text = text.replace("∞", "\\infty")

        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _strip_trailing_punctuation(self, text: str) -> str:
        text = text.strip()
        while text and text[-1] in ".;，。；":
            # Avoid stripping decimal point from something like "3."
            if len(text) >= 2 and text[-1] == "." and text[-2].isdigit():
                break
            text = text[:-1].strip()
        return text

    def _to_decimal_string(self, value: Any) -> str:
        """
        Convert a Decimal/Fraction/float-like value to a canonical numeric string.

        Examples:
            5.0    -> "5"
            3.2500 -> "3.25"
            1e-3   -> "0.001"
        """
        try:
            dec = Decimal(str(value))
        except (InvalidOperation, ValueError):
            return "INVALID"

        if not dec.is_finite():
            return "INVALID"

        dec = dec.normalize()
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
    def _has_expensive_power(self, text: Any) -> bool:
        compact = re.sub(r"\s+", "", str(text or ""))

        # Exponent towers such as 3^{3^{333}} or 3^(3**333).
        if re.search(r"(?:\^|\*\*)\([^)]*(?:\^|\*\*)", compact):
            return True

        if re.search(r"\^\{[^{}]*(?:\^|\*\*)", compact):
            return True

        return False

    def _extract_latex_frac(self, text: str) -> Optional[str]:
        """
        Extract the last numeric LaTeX fraction, e.g. \\frac{3}{2}.
        """
        text = self._clean_text(text)

        matches = re.findall(
            r"\\frac\s*\{\s*([-+]?\d+)\s*\}\s*\{\s*([-+]?\d+)\s*\}",
            text,
        )

        if matches:
            num, den = matches[-1]
            return self._fraction_to_decimal_string(num, den)

        return None

    def _extract_plain_fraction(self, text: str) -> Optional[str]:
        """
        Extract the last plain numeric fraction, e.g. 3/2.
        """
        text = self._clean_text(text)

        matches = re.findall(
            r"(?<![\w.])([-+]?\d+)\s*/\s*([-+]?\d+)(?![\w.])",
            text,
        )

        if matches:
            num, den = matches[-1]
            return self._fraction_to_decimal_string(num, den)

        return None

    def extract_boxed_content(self, text: Any) -> str:
        """
        Extract the last \\boxed{...} content.

        Supports nested braces such as:
            \\boxed{\\frac{3}{2}}
            \\boxed{25\\pi\\sqrt{30}}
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
    # Numeric normalization
    # ============================================================

    def normalize_numeric_text(self, text: Any, allow_last_number: bool = False) -> str:
        """
        Normalize numeric answer text.

        Important:
            allow_last_number=False is safer for DeepMath gold answers.
            Otherwise expressions like 25\\pi\\sqrt{30} may be wrongly parsed as 30.

        Handles:
            "66"              -> "66"
            "-1"              -> "-1"
            "3.2500"          -> "3.25"
            "1e-3"            -> "0.001"
            "\\frac{3}{2}"    -> "1.5"
            "3/2"             -> "1.5"
            "\\boxed{7}"      -> "7"
            "answer = 42"     -> "42"
        """
        text = self._clean_text(text)
        text = self._strip_trailing_punctuation(text)

        if not text:
            return "INVALID"

        # Boxed answer
        boxed = self.extract_boxed_content(text)
        if boxed:
            return self.normalize_numeric_text(
                boxed,
                allow_last_number=allow_last_number,
            )

        # Prefer RHS of simple equations such as x = 66 or answer = -1.
        eq_matches = re.findall(
            r"(?:^|[^A-Za-z0-9_])"
            r"(?:answer|ans|result|value|total|n|x|y|a)?"
            r"\s*=\s*"
            r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?:\s*/\s*[-+]?\d+)?)",
            text,
            flags=re.IGNORECASE,
        )

        if eq_matches:
            candidate = eq_matches[-1]

            frac = self._extract_plain_fraction(candidate)
            if frac is not None and frac != "INVALID":
                return frac

            return self.normalize_numeric_text(candidate, allow_last_number=False)

        # Exact numeric LaTeX fraction
        full_latex_frac = re.fullmatch(
            r"([-+]?)\s*\\frac\s*\{\s*([-+]?\d+)\s*\}\s*\{\s*([-+]?\d+)\s*\}",
            text,
        )

        if full_latex_frac:
            sign = -1 if full_latex_frac.group(1) == "-" else 1
            return self._fraction_to_decimal_string(
                str(sign * int(full_latex_frac.group(2))),
                full_latex_frac.group(3),
            )

        # Exact plain fraction
        full_plain_frac = re.fullmatch(
            r"([-+]?\d+)\s*/\s*([-+]?\d+)",
            text,
        )

        if full_plain_frac:
            return self._fraction_to_decimal_string(
                full_plain_frac.group(1),
                full_plain_frac.group(2),
            )

        # Remove percent/degree markers after preserving number.
        numeric_text = text.replace("\\%", " ")
        numeric_text = numeric_text.replace("%", " ")
        numeric_text = numeric_text.replace("^\\circ", " ")
        numeric_text = numeric_text.replace("°", " ")

        num_pat = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

        # Exact numeric answer only.
        if re.fullmatch(num_pat, numeric_text.strip()):
            return self._to_decimal_string(numeric_text.strip())

        # Last-number fallback. This is dangerous for symbolic expressions,
        # so only use it after symbolic parsing fails.
        if allow_last_number:
            frac = self._extract_latex_frac(text)
            if frac is not None and frac != "INVALID":
                return frac

            frac = self._extract_plain_fraction(text)
            if frac is not None and frac != "INVALID":
                return frac

            matches = re.findall(num_pat, numeric_text)
            if matches:
                return self._to_decimal_string(matches[-1])

        return "INVALID"

    # ============================================================
    # Symbolic normalization
    # ============================================================

    def _latex_frac_to_text(self, text: str) -> str:
        """
        Convert simple LaTeX fractions into parser-friendly form.

        Examples:
            \\frac{1}{2}   -> (1)/(2)
            \\frac{\\pi}{2} -> (\\pi)/(2)
        """
        pattern = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")

        prev = None
        while prev != text:
            prev = text
            text = pattern.sub(r"(\1)/(\2)", text)

        return text

    def _latex_sqrt_to_text(self, text: str) -> str:
        """
        Convert simple LaTeX square roots.

        Example:
            \\sqrt{30} -> sqrt(30)
        """
        pattern = re.compile(r"\\sqrt\s*\{([^{}]+)\}")

        prev = None
        while prev != text:
            prev = text
            text = pattern.sub(r"sqrt(\1)", text)

        return text

    def _latex_to_sympy_text(self, text: Any) -> str:
        """
        Convert common final-answer LaTeX into a SymPy-friendly expression.

        Handles:
            25\\pi\\sqrt{30} -> 25 pi sqrt(30)
            25*pi*sqrt(30)   -> 25*pi*sqrt(30)
            e - 1            -> E - 1
            \\frac{\\pi}{2}   -> (pi)/(2)
        """
        text = self._clean_text(text)
        text = self._strip_trailing_punctuation(text)

        if not text:
            return ""

        # Remove common final-answer prefixes if they remain.
        text = re.sub(
            r"^(?:the\s+)?(?:final\s+)?(?:answer|result|value)\s*(?:is|=|:|：)\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()

        # Convert LaTeX structures before removing braces.
        text = self._latex_frac_to_text(text)
        text = self._latex_sqrt_to_text(text)

        # Powers:
        # x^{2} -> x**(2)
        # x^2   -> x**2
        text = re.sub(r"\^\s*\{([^{}]+)\}", r"**(\1)", text)
        text = re.sub(r"\^\s*([-+]?\w+)", r"**\1", text)

        replacements = {
            "\\pi": " pi ",
            "\\cdot": "*",
            "\\times": "*",
            "\\infty": "oo",
            "+\\infty": "oo",
            "-\\infty": "-oo",
            "\\ln": "log",
            "\\log": "log",
            "\\sin": "sin",
            "\\cos": "cos",
            "\\tan": "tan",
            "\\exp": "exp",
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        # Remove remaining harmless braces.
        text = text.replace("{", "(").replace("}", ")")

        # Treat standalone e as Euler's number.
        # This makes "e - 1" comparable with "E - 1" and "\\mathrm{e}-1".
        text = re.sub(
            r"(?<![A-Za-z0-9_])e(?![A-Za-z0-9_])",
            "E",
            text,
        )

        # Split compact products such as e^{tA} -> E**(t*A). This is deliberately
        # narrow so ordinary words are not broken into letter products.
        text = re.sub(r"(?<=[a-z])(?=[A-Z])", "*", text)

        # Normalize infinity written in plain text.
        text = re.sub(
            r"(?<![A-Za-z0-9_])infinity(?![A-Za-z0-9_])",
            "oo",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"(?<![A-Za-z0-9_])inf(?![A-Za-z0-9_])",
            "oo",
            text,
            flags=re.IGNORECASE,
        )

        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _to_sympy_expr(self, text: Any):
        if not _HAS_SYMPY:
            return None

        s = self._latex_to_sympy_text(text)

        if not s or s == "INVALID":
            return None

        if len(s) > 120:
            return None

        # Avoid SymPy parsing/evaluating exponent towers like 3^{3^{333}}.
        if self._has_expensive_power(str(text)) or self._has_expensive_power(s):
            return None

        bad_markers = ["\\", "=", "<", ">", "[", "]"]
        if any(marker in s for marker in bad_markers):
            return None

        local_dict = {
            "pi": sp.pi,
            "E": sp.E,
            "e": sp.E,
            "oo": sp.oo,
            "sqrt": sp.sqrt,
            "log": sp.log,
            "ln": sp.log,
            "exp": sp.exp,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
        }
        if self._looks_expensive_for_sympy(str(text)) or self._looks_expensive_for_sympy(s):
            return None

        try:
            expr = parse_expr(
                s,
                local_dict=local_dict,
                transformations=_SYMPY_TRANSFORMS,
                evaluate=False,
            )
            return expr
        except Exception:
            return None

    def _normalize_symbolic_text(self, text: Any) -> str:
        """
        Normalize symbolic answer text.

        With SymPy available:
            25\\pi\\sqrt{30} -> 25*pi*sqrt(30)
            25*pi*sqrt(30)   -> 25*pi*sqrt(30)
            e - 1            -> -1 + E

        Without SymPy:
            use deterministic string normalization.
        """
        text = str(text or "").strip()

        if not text:
            return "INVALID"

        expr = self._to_sympy_expr(text)
        if expr is not None:
            # ``parse_expr(..., evaluate=False)`` can occasionally construct
            # a mixed symbolic/boolean object from malformed model output
            # (for example an expression containing a logical ``Not``).
            # SymPy's printer then raises while trying to order it.  This is
            # an extraction failure, not a rollout-fatal error: fall through
            # to the conservative string normalizer below.
            try:
                return str(expr)
            except Exception:
                pass

        s = self._latex_to_sympy_text(text)

        if not s:
            return "INVALID"

        # Fallback string canonicalization.
        s = s.replace("−", "-")
        s = s.replace("\\pi", "pi")
        s = s.replace("\\infty", "oo")

        # Remove spaces around common operators.
        s = re.sub(r"\s*([+\-*/(),])\s*", r"\1", s)

        # Convert remaining implicit multiplication spaces:
        # "25 pi sqrt(30)" -> "25*pi*sqrt(30)"
        s = re.sub(r"(?<=[0-9A-Za-z)])\s+(?=[A-Za-z(])", "*", s)

        s = s.replace("{", "(").replace("}", ")")
        s = s.lower()

        return s if s else "INVALID"

    def _looks_expensive_for_sympy(self, text: Any) -> bool:
        compact = re.sub(r"\s+", "", str(text or ""))

        if "!" in compact or "factorial" in compact.lower():
            return True

        # Huge explicit exponent: 10**265252859812...
        if re.search(r"(?:\*\*|\^)\(?[-+]?\d{6,}", compact):
            return True

        # Nested or factorial exponent.
        if re.search(r"(?:\*\*|\^)\([^)]*(?:\*\*|\^|!)", compact):
            return True

        return False

    def normalize_answer(self, text: Any, allow_last_number: bool = False) -> str:
        """
        Normalize DeepMath final answer.

        Priority:
            1. boxed content
            2. boolean yes/no/true/false normalization
            3. exact numeric normalization
            4. symbolic normalization
            5. last-number fallback only if allowed

        This avoids corrupting symbolic expressions:
            25\\pi\\sqrt{30} should not become 30
            e - 1 should not become 1
            Yes should not become E*Y*s
            No should not become o
        """
        text = str(text or "").strip()

        if not text:
            return "INVALID"

        # Prefer boxed content if present.
        boxed = self.extract_boxed_content(text)
        if boxed:
            return self.normalize_answer(boxed, allow_last_number=allow_last_number)

        bool_answer = self._normalize_bool_text(text)
        if bool_answer != "INVALID":
            return bool_answer

        # 1) Exact numeric normalization only.
        numeric = self.normalize_numeric_text(text, allow_last_number=False)
        if numeric != "INVALID":
            return numeric

        # 2) Symbolic expression normalization.
        symbolic = self._normalize_symbolic_text(text)
        if symbolic != "INVALID":
            return symbolic

        # 3) Last-number fallback only after symbolic parsing fails.
        if allow_last_number:
            numeric_last = self.normalize_numeric_text(text, allow_last_number=True)
            if numeric_last != "INVALID":
                return numeric_last

        return "INVALID"

    def _is_decimal(self, text: Any) -> bool:
        try:
            Decimal(str(text))
            return True
        except Exception:
            return False

    def _sympy_cancel_is_zero(
        self,
        diff: Any,
        timeout_seconds: float = 2.0,
    ) -> Optional[bool]:
        """
        Run the expensive SymPy cancellation check with a small timeout.

        signal-based timeout only works safely in the main thread. In worker
        threads, skip this optional equivalence check instead of risking a
        process-wide hang during benchmark scoring.
        """
        if not _HAS_SYMPY:
            return None

        if threading.current_thread() is not threading.main_thread():
            return None

        if (
            not hasattr(signal, "SIGALRM")
            or not hasattr(signal, "setitimer")
            or not hasattr(signal, "ITIMER_REAL")
        ):
            return None

        def _handle_timeout(signum, frame):
            raise TimeoutError("SymPy cancellation timed out")

        old_handler = None
        old_timer = (0.0, 0.0)

        try:
            old_handler = signal.getsignal(signal.SIGALRM)
            old_timer = signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, _handle_timeout)
            signal.setitimer(signal.ITIMER_REAL, float(timeout_seconds))
            return bool(sp.cancel(diff) == 0)

        except TimeoutError:
            return None

        except Exception:
            return None

        finally:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)
                if old_timer and old_timer[0] > 0:
                    signal.setitimer(signal.ITIMER_REAL, old_timer[0], old_timer[1])
            except Exception:
                pass

    def extract_number(self, text: str) -> Optional[float]:
        """
        Return the last numeric value as a float.

        Prefer:
            parse_prediction()
            normalize_answer()
            is_correct()
        """
        normalized = self.normalize_numeric_text(text, allow_last_number=True)

        if normalized == "INVALID":
            return None

        try:
            return float(normalized)
        except ValueError:
            return None

    # ============================================================
    # Benchmark-style interfaces for layered graph pipeline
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
        """
        DeepMath jsonl format:
            {
            "id": "...",
            "source": "DeepMath-103K",
            "question": "...",
            "final_answer": "...",
            "difficulty": ...,
            "topic": "..."
            }

        Important:
            Return the raw gold answer here, except for a lightweight A/B ->
            True/False fix on tasks that explicitly ask "true or false".

            Do NOT normalize the gold answer in get_gold_answer(), because this
            function is called before the first API request during rollout
            construction. If normalization triggers SymPy parsing/simplification,
            some samples may block before [API_START].
            The A/B fix below is regex-only and does not call SymPy.

            Normalization is already handled later in is_correct()/calculate_score().
        """
        answer = str(problem.get("final_answer", "")).strip()

        if not answer:
            answer = str(problem.get("answer", "")).strip()

        # A small subset of DeepMath true/false rows stores A/B instead of
        # True/False. Keep ordinary multiple-choice A/B/C/D rows untouched.
        if self._question_requests_true_false(problem.get("question", "")):
            letter = answer.strip().lower()
            if letter == "a":
                return "True"
            if letter == "b":
                return "False"

        return answer

    def parse_prediction(self, raw_output: str) -> str:
        raw_text = str(raw_output or "").strip()

        if not raw_text:
            return "INVALID"

        # 1) Prefer the last boxed answer in the full output. This avoids a
        # common pattern like "Final Answer:\n\n$$\n\\boxed{...}", where a loose
        # final-answer regex would otherwise capture only "$$".
        boxed = self.extract_boxed_content(raw_text)
        if boxed:
            normalized_boxed = self.normalize_answer(
                boxed,
                allow_last_number=True,
            )
            if normalized_boxed != "INVALID":
                return normalized_boxed

        # 2) Prefer explicit final-answer tags.
        # Use the last tag if multiple exist.
        special_patterns = [
            r"\[ANSWER\]\s*:\s*(.*)",
            r"\[FINAL_ANSWER\]\s*:\s*(.*)",
            r"\[FINISH\]\s*:\s*(.*)",
            r"final answer\s*[:：]\s*(.*)",
            r"answer\s*[:：]\s*(.*)",
        ]

        working_text = raw_text

        for pat in special_patterns:
            matches = re.findall(pat, working_text, flags=re.IGNORECASE)
            if matches:
                extracted = matches[-1].strip()
                if extracted and extracted not in {"$", "$$"}:
                    working_text = extracted
                    break

        # 3) Prefer boxed answer after tag extraction too.
        boxed = self.extract_boxed_content(working_text)
        if boxed:
            normalized_boxed = self.normalize_answer(
                boxed,
                allow_last_number=True,
            )
            if normalized_boxed != "INVALID":
                return normalized_boxed

        # 4) Official GSM-style delimiter if model uses it.
        hash_matches = re.findall(r"####\s*(.+)", working_text)
        if hash_matches:
            normalized_hash = self.normalize_answer(
                hash_matches[-1],
                allow_last_number=True,
            )
            if normalized_hash != "INVALID":
                return normalized_hash

        # 5) Last nonempty line is usually the final answer line.
        lines = [line.strip() for line in working_text.splitlines() if line.strip()]

        if lines:
            normalized_last = self.normalize_answer(
                lines[-1],
                allow_last_number=True,
            )
            if normalized_last != "INVALID":
                return normalized_last

        # 6) Full fallback.
        return self.normalize_answer(working_text, allow_last_number=True)

    def repair_prediction(self, raw_output: str, task_text: str = "") -> str:
        """
        Lightweight deterministic repair hook used by some pipelines.
        """
        return self.parse_prediction(raw_output)

    def is_correct(self, prediction: Any, gold_answer: Any) -> bool:
        pred = self.normalize_answer(prediction, allow_last_number=True)
        gold = self.normalize_answer(gold_answer, allow_last_number=False)

        if self._answers_equivalent(pred, gold):
            return True

        if pred == "INVALID" or gold == "INVALID":
            return str(prediction).strip() == str(gold_answer).strip()

        if self._is_decimal(pred) and self._is_decimal(gold):
            try:
                return abs(Decimal(pred) - Decimal(gold)) <= Decimal("1e-6")
            except Exception:
                pass

        if _HAS_SYMPY:
            pred_expr = self._to_sympy_expr(pred)
            gold_expr = self._to_sympy_expr(gold)

            if pred_expr is not None and gold_expr is not None:
                try:
                    diff = pred_expr - gold_expr

                    if diff == 0:
                        return True

                    cancel_ok = self._sympy_cancel_is_zero(diff)
                    if cancel_ok is not None:
                        return cancel_ok

                except Exception:
                    pass

        return self._answers_equivalent(pred, gold)

    def build_generator_prompt(self, task_text: str, final_layer_outputs: List[dict]) -> str:
        """
        Dataset-specific generator prompt.

        The final answer is required to be boxed for robust parsing.
        """
        return build_math_generator_prompt(
            task_text=task_text,
            final_layer_outputs=final_layer_outputs,
            benchmark_name="DeepMath",
            boxed_answer_format="\\boxed{<answer>}",
            answer_guidance=(
                "The boxed answer should be a single value or mathematical expression, "
                "without units or explanation inside the box."
            ),
        )

    # ============================================================
    # Original score interface
    # ============================================================

    def calculate_score(self, expected_output: Any, prediction: Any) -> Tuple[float, Any]:
        if prediction is None or str(prediction).strip().upper() == "INVALID":
            return 0.0, prediction

        extracted = self.parse_prediction(str(prediction))
        expected = self.normalize_answer(expected_output, allow_last_number=False)

        if extracted == "INVALID" or expected == "INVALID":
            score = 1.0 if str(expected_output).strip() == str(prediction).strip() else 0.0
            return score, prediction

        correct = self.is_correct(extracted, expected)
        return (1.0 if correct else 0.0), extracted
