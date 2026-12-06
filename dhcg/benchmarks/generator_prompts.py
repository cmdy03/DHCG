

MOA_AGGREGATION_SYSTEM_PROMPT = """You are given responses produced by several open-source models
for the latest user query.

Your task is to synthesize them into one high-quality response.

Requirements:
1. Critically evaluate the provided responses.
2. Recognize that some information may be biased or incorrect.
3. Do not simply copy or repeat the candidate answers.
4. Produce a refined, accurate, and comprehensive response.
5. Ensure that the result is well-structured, coherent, accurate, and reliable.
"""


def build_moa_aggregation_system_prompt() -> str:
    return MOA_AGGREGATION_SYSTEM_PROMPT





import re
from typing import Any, List, Sequence


def format_agent_outputs(final_layer_outputs: List[dict]) -> str:
    blocks = []

    for item in final_layer_outputs:
        role_name = item.get("role_name", "UnknownRole")
        output = item.get("output", "")
        blocks.append(
            f"[Role]: {role_name}\n"
            f"[Output]:\n{output}"
        )

    return "\n\n----------------\n\n".join(blocks)


def build_answer_generator_prompt(
    task_text: str,
    final_layer_outputs: List[dict],
    benchmark_name: str,
    benchmark_requirements: Sequence[str],
    final_line_format: str,
    task_label: str = "Task",
    outputs_label: str = "Final-layer outputs",
) -> str:
    joined = format_agent_outputs(final_layer_outputs)

    requirement_lines = [
        "Start from the useful work in the agent outputs and use the original task to settle anything that remains unclear.",
        "When outputs disagree, follow the reasoning, calculation, evidence, or test feedback that directly supports the answer.",
        "Set aside outputs that are unsupported, inconsistent, or clearly erroneous.",
        "Do not write a full solution transcript or restate the agent outputs.",
        "If explanation is useful, give the reasoning needed to make the final answer clear before the final answer line.",
    ]
    for req in benchmark_requirements:
        text = str(req).strip()
        if text:
            requirement_lines.append(text)

    numbered_requirements = "\n".join(
        f"{idx}. {line}" for idx, line in enumerate(requirement_lines, start=1)
    )

    return (
        "You are the final answer generator for a hierarchical multi-agent reasoning system.\n"
        f"Aggregate the provided agent outputs for the {benchmark_name} task and produce the final answer.\n\n"
        "Requirements:\n"
        f"{numbered_requirements}\n"
        f"{len(requirement_lines) + 1}. On the absolute final line, output exactly:\n"
        f"{final_line_format}\n\n"
        f"{task_label}:\n"
        f"{task_text}\n\n"
        f"{outputs_label}:\n"
        f"{joined}\n"
    )
def format_numbered_model_responses(final_layer_outputs: List[dict]) -> str:
    blocks = []
    for index, item in enumerate(final_layer_outputs, start=1):
        role_name = item.get("role_name", "UnknownRole")
        output = item.get("output", "")
        blocks.append(f"{index}. [Role: {role_name}]\n{output}")
    return "\n\n".join(blocks)

def build_code_generator_prompt(
    task_text: str,
    final_layer_outputs: List[dict],
    benchmark_name: str,
    return_instruction: str = "Return the complete Python code.",
) -> str:
    responses = format_numbered_model_responses(final_layer_outputs)

    requirement_lines = [
        "Preserve the required public API from the task prompt.",
        (
            "When a candidate has '[Worker Code Test Feedback]' with "
            "'passed: True', preserve its verified behavior unless it "
            "conflicts with the task."
        ),
        "When feedback reports a failure, identify and correct the related behavior.",
        "Do not blindly combine incompatible implementations.",
        (
            "Return executable Python code only, with any required imports "
            "and helpers. Do not use Markdown fences, tests, or answer tags."
        ),
    ]
    requirements = "\n".join(f"- {line}" for line in requirement_lines)

    return (
        "Question:\n"
        f"{task_text}\n\n"
        "Responses from models:\n\n"
        f"{responses}\n\n"
        "Additional requirements:\n"
        "For this programming task, use the candidate implementations and "
        "test feedback to produce one correct implementation.\n"
        f"{requirements}\n\n"
        "At the end, output:\n"
        f"{return_instruction}"
    )


def build_multiple_choice_generator_prompt(
    task_text: str,
    final_layer_outputs: List[dict],
    benchmark_name: str,
    choices: Sequence[str],
    task_label: str = "Question",
    outputs_label: str = "Agent outputs",
) -> str:
    joined = format_agent_outputs(final_layer_outputs)
    choice_letters = [
        str(choice).strip().upper()
        for choice in choices
        if str(choice).strip()
    ]
    choice_text = ", ".join(choice_letters)
    choice_slash_text = "/".join(choice_letters)

    return (
        "You are the final answer generator for a multiple-choice task.\n\n"
        f"{task_label}:\n"
        f"{task_text}\n\n"
        f"{outputs_label}:\n"
        f"{joined}\n\n"
        f"Choose one option from: {choice_text}.\n"
        "Use the outputs as references and select the option that best answers the question.\n\n"
        "Output exactly one JSON object on the last line:\n"
        f"{{\"answer\": \"<{choice_slash_text}>\"}}"
    )


def build_math_generator_prompt(
    task_text: str,
    final_layer_outputs: List[dict],
    benchmark_name: str,
    boxed_answer_format: str = "\\boxed{<final answer>}",
    answer_guidance: str = "",
    task_label: str = "Problem",
    outputs_label: str = "Agent outputs",
) -> str:
    joined = format_agent_outputs(final_layer_outputs)
    guidance = str(answer_guidance or "").strip()
    guidance_block = f"{guidance}\n" if guidance else ""

    return (
        "You are the final answer generator for a math task.\n\n"
        f"{task_label}:\n"
        f"{task_text}\n\n"
        f"{outputs_label}:\n"
        f"{joined}\n\n"
        "Use the outputs as references and select the answer that best fits the problem.\n"
        "Treat the original problem as the final authority.\n"
        f"{guidance_block}\n"
        "Output the final answer in a boxed expression on the last line.\n"
        f"Final line format: {boxed_answer_format}"
    )


PYTHON_CODE_GENERATOR_REQUIREMENTS = [
    "Review the task prompt and the agent outputs, including candidate code and test feedback.",
    "Write the final Python solution, preserving the required public API from the task prompt.",
    "Include any imports or helper functions needed by the solution.",
    "Return the implementation itself, without a prose rationale; comments are welcome when they improve readability.",
    "Return executable Python code only, without Markdown fences, tests, or answer tags.",
]


def build_python_code_generator_prompt(
    task_text: str,
    final_layer_outputs: List[dict],
    benchmark_name: str = "Python",
) -> str:
    return build_code_generator_prompt(
        task_text=task_text,
        final_layer_outputs=final_layer_outputs,
        benchmark_name=benchmark_name,
        return_instruction="Return the complete Python code.",
    )


def extract_python_code_with_leading_context(raw_text: str) -> str:
    text = str(raw_text or "").strip()
    if not text:
        return ""

    def_match = re.search(
        r"^\s*(?:async\s+)?def\s+\w+\s*\(",
        text,
        flags=re.MULTILINE,
    )
    if not def_match:
        return text

    prefix = text[:def_match.start()]
    preserved = []
    for line in reversed(prefix.splitlines()):
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith("#")
            or re.match(r"^(?:from\s+\S+\s+import\s+.+|import\s+.+)$", stripped)
        ):
            preserved.append(line)
            continue
        break

    preserved.reverse()
    leading = "\n".join(preserved).strip()
    code = text[def_match.start():].strip()
    if leading:
        return f"{leading}\n{code}".strip()
    return code
