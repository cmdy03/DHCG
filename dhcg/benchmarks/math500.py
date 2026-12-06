from dhcg.benchmarks.generator_prompts import build_math_generator_prompt
from dhcg.benchmarks.math import MATHBenchmark


class MATH500Benchmark(MATHBenchmark):
    def build_generator_prompt(self, task_text: str, final_layer_outputs: list[dict]) -> str:
        return build_math_generator_prompt(
            task_text=task_text,
            final_layer_outputs=final_layer_outputs,
            benchmark_name="MATH-500",
            boxed_answer_format="\\boxed{<final answer>}",
            answer_guidance=(
                "The boxed answer should answer exactly what the problem asks, "
                "not an intermediate value."
            ),
            outputs_label="Final-layer outputs",
        )
