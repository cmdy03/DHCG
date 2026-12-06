from dhcg.benchmarks.mmlu import MMLUBenchmark


class MMLUProBenchmark(MMLUBenchmark):
    VALID_CHOICES = set("ABCDEFGHIJ")
    BENCHMARK_DISPLAY_NAME = "MMLU-Pro multiple-choice"
