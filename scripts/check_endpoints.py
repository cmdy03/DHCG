"""Send one short Chat Completions request per DHCG role; no benchmark data is sent."""

import argparse
import sys
from pathlib import Path

import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infer import call_with_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    failed = False
    for role in ("planner", "worker", "generator"):
        cfg = config.get(role) or {}
        try:
            result = call_with_cfg(cfg, "You are a helpful assistant.", "Reply with OK.",
                                   max_tokens=32, timeout=30)
            if not str(result["text"]).strip():
                raise ValueError("empty message.content")
        except Exception as exc:
            # Do not echo raw provider errors, prompts, URLs, keys or response bodies.
            status = ""
            cause = exc.__cause__
            if isinstance(cause, requests.HTTPError) and cause.response is not None:
                status = f" HTTP {cause.response.status_code}"
            print(f"FAIL {role}:{status} {type(exc).__name__}; check endpoint, model ID, "
                  "authentication, supported parameters and visible text output.", file=sys.stderr)
            failed = True
        else:
            print(f"OK {role}: {cfg['model']}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
