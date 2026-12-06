"""Rebuild local-only DHCG splits and verify complete ordered records offline."""

import argparse
import csv
import hashlib
import itertools
import json
import string
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "data/splits.json").read_text(encoding="utf-8"))
ORDER = MANIFEST["order"]
LETTERS = string.ascii_uppercase


def encoded(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def signature(row):
    return hashlib.sha256(encoded(row)).hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        if Path(path).suffix.lower() == ".json":
            data = json.load(handle)
            if not isinstance(data, list):
                raise ValueError("Expected a JSON array (or a .jsonl file).")
            return data
        return [json.loads(line) for line in handle if line.strip()]


def verify(rows, rel):
    expected = MANIFEST["files"][rel]
    digest = hashlib.sha256()
    for row in rows:
        digest.update(encoded(row) + b"\n")
    if len(rows) != expected["rows"] or digest.hexdigest() != expected["sha256"]:
        raise ValueError(f"{rel}: wrong content or order; expected {expected['rows']} paper-split rows.")


def restore(candidates, keys, name):
    targets = set(keys)
    found = {}
    for row in candidates:
        key = signature(row)
        if key in targets:
            found[key] = row
    if set(found) != targets:
        raise ValueError(f"{name}: matched {len(found)}/{len(targets)} rows; check the upstream version.")
    return [found[key] for key in keys]


def options_text(question, options):
    return question + "\n\nThe options are: " + " ".join(
        f"({LETTERS[i]}) {opt}" for i, opt in enumerate(options)
    )


def gpqa_candidates(path):
    # Match the submitted version, including its original choice order; no
    # benchmark text, answer key or local participant metadata is distributed.
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            question = row["Pre-Revision Question"]
            choices = [row["Pre-Revision Correct Answer"]] + [
                row[f"Pre-Revision Incorrect Answer {i}"] for i in (1, 2, 3)
            ]
            for permutation in itertools.permutations(range(4)):
                opts = [choices[i] for i in permutation]
                for variant in {tuple(opts), tuple(v.replace("\u2028", "") for v in opts)}:
                    yield {"question": options_text(question, variant),
                           "gold_answer": LETTERS[permutation.index(0)]}


def aime_candidates(rows):
    for row in rows:
        for i in range(len(ORDER["aime_test"])):
            yield {"problem": row.get("problem", row.get("question")),
                   "answer": int(row["answer"]), "id": str(i)}


def math500(rows):
    by_id = {r["unique_id"]: r for r in rows}
    for key in ORDER["math500_test"]:
        raw = by_id[key]
        level = int(str(raw["level"]).split()[-1])
        yield {"id": key, "source": "HuggingFaceH4/MATH-500", "problem": raw["problem"],
               "level": f"Level {level}", "difficulty": level, "type": raw["subject"],
               "subject": raw["subject"], "solution": raw["solution"],
               "answer": raw["answer"], "unique_id": key}


def mmlu_pro(rows):
    by_id = {int(r["question_id"]): r for r in rows}
    def clean(value):
        return " ".join(str(value or "").split())
    for key, local in ORDER["mmlu_pro_test"]:
        raw = by_id[key]
        yield {"question": options_text(clean(raw["question"]), [clean(v) for v in raw["options"]]),
               "gold_answer": LETTERS[int(raw["answer_index"])], "subject": clean(raw["category"]),
               "local_idx": local, "real_idx": key}


def materialize(root, name, rows):
    rel = f"eval/{name}.jsonl"
    rows = list(rows)
    verify(rows, rel)
    path = root / rel
    if path.exists():
        verify(read_rows(path), rel)  # Never overwrite a user's differing copy.
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"OK {rel} ({len(rows)} rows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--aime", type=Path, help="Local AIME 2025 JSONL/JSON with problem and answer")
    parser.add_argument("--gpqa-csv", type=Path, help="Authorized GPQA Diamond CSV with pre-revision columns")
    for name in ("math500", "mmlu-pro"):
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--" + name, type=Path, help="Local upstream JSONL or JSON array")
        group.add_argument("--hf-" + name, action="store_true", help="Load upstream test split with datasets")
    parser.add_argument("--verify", choices=["bundled", "eval", "train", "all"])
    args = parser.parse_args()
    if not any([args.verify, args.aime, args.gpqa_csv, args.math500, args.mmlu_pro,
                args.hf_math500, args.hf_mmlu_pro]):
        parser.error("choose a data source or --verify")
    if args.aime:
        materialize(args.data_dir, "aime_test", restore(
            aime_candidates(read_rows(args.aime)), ORDER["aime_test"], "AIME"))
    if args.gpqa_csv:
        materialize(args.data_dir, "gpqa_test", restore(
            gpqa_candidates(args.gpqa_csv), ORDER["gpqa_test"], "GPQA"))
    for name, path, hf, source, convert in (
        ("math500_test", args.math500, args.hf_math500, "HuggingFaceH4/MATH-500", math500),
        ("mmlu_pro_test", args.mmlu_pro, args.hf_mmlu_pro, "TIGER-Lab/MMLU-Pro", mmlu_pro),
    ):
        if hf:
            from datasets import load_dataset
            materialize(args.data_dir, name, convert(load_dataset(source, split="test")))
        elif path:
            materialize(args.data_dir, name, convert(read_rows(path)))
    if args.verify:
        for rel in MANIFEST["files"]:
            public = rel.endswith("_public_test.jsonl")
            train = rel.startswith("train/") or rel == "kodcode_public_test.jsonl"
            if args.verify == "bundled" and Path(rel).stem in ORDER:
                continue
            if args.verify == "eval" and train or args.verify == "train" and not train:
                continue
            rows = read_rows(args.data_dir / rel)
            verify(rows, rel)
            print(f"OK {rel} ({len(rows)} {'public-test ' if public else ''}rows)")


if __name__ == "__main__":
    main()
