"""Benchmark registry used by DHCG rollout and inference."""

bench_dic = {
    "GSM8K": {"module_name": "GSM8KBenchmark", "benchmark_name": "gsm8k"},
    "AIME": {"module_name": "AIMEBenchmark", "benchmark_name": "aime"},
    "MATH-500": {"module_name": "MATH500Benchmark", "benchmark_name": "math500"},
    "GPQA": {"module_name": "GPQABenchmark", "benchmark_name": "gpqa"},
    "MMLU_PRO": {"module_name": "MMLUProBenchmark", "benchmark_name": "mmlu_pro"},
    "HumanEval": {"module_name": "HumanEvalBenchmark", "benchmark_name": "humaneval"},
    "MBPP": {"module_name": "MBPPBenchmark", "benchmark_name": "mbpp"},
    "DeepMath": {"module_name": "DeepMathBenchmark", "benchmark_name": "deepmath"},
    "KodCode": {"module_name": "KodCodeBenchmark", "benchmark_name": "kodcode"},
}
