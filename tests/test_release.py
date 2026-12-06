"""Offline client and preference tests; synthetic questions and a loopback server only."""

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_action_aware_dpo_pairs import compare_action_pair


class MockChat(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, req["model"]))
        if self.path != "/v1/chat/completions" or req["model"] not in {"planner", "worker"}:
            self.send_error(404)
            return
        prompt = req["messages"][-1]["content"]
        if prompt == "Reply with OK.":
            answer = "OK"
        elif req["model"] == "planner":
            if "[STAGE]: INIT" in prompt:
                out = {"planning_reason": "A single arithmetic specialist is sufficient.",
                       "agent_roles": [{"role_name": "Solver", "instruction_prompt": "Compute the sum."}]}
            else:
                out = {"planning_reason": "Solver has supplied the result.", "action": "FINALIZE",
                       "final_source_role_names": ["Solver"], "agent_roles": []}
            answer = json.dumps(out)
        else:
            answer = "#### 12"
        data = json.dumps({"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class ReleaseTests(unittest.TestCase):
    def test_registry_and_consolidated_adapters(self):
        from infer import build_benchmark
        from dhcg.params import bench_dic

        self.assertEqual(set(bench_dic), {
            "GSM8K", "AIME", "MATH-500", "GPQA", "MMLU_PRO", "HumanEval", "MBPP",
            "DeepMath", "KodCode",
        })
        adapters = {}
        for name, spec in bench_dic.items():
            with self.subTest(dataset=name):
                adapters[name], stem = build_benchmark(name)
                self.assertEqual(stem, spec["benchmark_name"])
                self.assertEqual(type(adapters[name]).__name__, spec["module_name"])

        math = adapters["MATH-500"]
        self.assertTrue(math.is_correct(math.parse_prediction(r"\boxed{12}"), "12"))
        self.assertIn(r"\boxed{<final answer>}", math.build_generator_prompt("Add six and six.", []))
        mmlu = adapters["MMLU_PRO"]
        self.assertEqual(mmlu.choice_letters(), list("ABCDEFGHIJ"))
        self.assertTrue(mmlu.is_correct(mmlu.parse_prediction('{"answer":"J"}'), "J"))

    def test_kodcode_public_and_final_scorers(self):
        from dhcg.benchmarks.kodcode import KodCodeBenchmark

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "kodcode_public_test.jsonl"
            visible = "def test_zero():\n    assert twice(0) == 0"
            path.write_text(json.dumps({"task_id": "demo", "entry_point": "twice", "test": visible}) + "\n")
            adapter = KodCodeBenchmark("KodCode", temp, "")
            problem = {"task_id": "demo", "entry_point": "twice", "prompt": "Double the input.",
                       "test": "def test_two():\n    assert twice(2) == 4"}
            gold = adapter.get_gold_answer(problem)
            self.assertEqual(gold["public_tests"], [visible])
            wrong = "def twice(x):\n    return 0"
            self.assertTrue(adapter.run_public_tests(wrong, problem["prompt"], "twice")[0])
            self.assertFalse(adapter.is_correct(wrong, gold))
            self.assertTrue(adapter.is_correct("def twice(x):\n    return 2*x", gold))

    def test_full_supplied_split_and_role_preflight(self):
        with tempfile.TemporaryDirectory() as temp, ThreadingHTTPServer(("127.0.0.1", 0), MockChat) as server:
            server.calls = []
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                root = Path(temp)
                config = yaml.safe_load((ROOT / "config/default.yaml").read_text())
                for role in ("planner", "worker", "generator"):
                    config[role].update(base_url=f"http://127.0.0.1:{server.server_port}/v1", api_key=None)
                local = root / "config.yaml"
                local.write_text(yaml.safe_dump(config))
                def cli(*args):
                    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT,
                                          capture_output=True, text=True, timeout=25)
                ready = cli("scripts/check_endpoints.py", "--config", local)
                self.assertEqual(ready.returncode, 0, ready.stderr)
                self.assertEqual([model for _, model in server.calls], ["planner", "worker", "worker"])
                problems = root / "synthetic.jsonl"
                problems.write_text("".join(json.dumps({"question": q, "answer": "12", "id": str(i)}) + "\n"
                                            for i, q in enumerate(["Add six and six.", "What is ten plus two?"])))
                evaluation = cli("infer.py", "--datasets", "GSM8K", "--config", local,
                                 "--data_files", problems, "--output_dir", root / "out", "--quiet")
                self.assertEqual(evaluation.returncode, 0, evaluation.stderr + evaluation.stdout[-1200:])
                summary = json.loads((root / "out/inference_summary-mixed-test.json").read_text())
                ds = summary["dataset_summaries"]["GSM8K"]
                self.assertEqual((ds["num_requested"], ds["num_problems"], ds["num_failed"], ds["accuracy"]),
                                 (2, 2, 0, 1.0))
                self.assertEqual(len(server.calls), 3 + 2 * 4)
                config["generator"]["model"] = "unavailable"
                local.write_text(yaml.safe_dump(config))
                bad = cli("scripts/check_endpoints.py", "--config", local)
                self.assertNotEqual(bad.returncode, 0)
                self.assertIn("FAIL generator: HTTP 404", bad.stderr)
            finally:
                server.shutdown()
                thread.join()

    def test_action_preferences(self):
        args = SimpleNamespace(min_descendants=1, min_finalize_descendants=1,
                               drop_both_zero_reward_same_action=True, zero_reward_tolerance=0,
                               same_action_margin=.03, cross_action_margin=.05,
                               max_cross_action_weight=1., max_same_action_weight=.5)
        a = dict(action="EXPAND", recursive_num_trajectories=3, mean_terminal_reward=.9,
                 discounted_task_reward=.9, recursive_return=.2)
        b = dict(a, action="FINALIZE", discounted_task_reward=.7, recursive_return=.6)
        self.assertIs(compare_action_pair(a, b, args)["chosen"], a)
        b["action"] = "EXPAND"
        self.assertIs(compare_action_pair(a, b, args)["chosen"], b)


if __name__ == "__main__":
    unittest.main()
