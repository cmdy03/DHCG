#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Weighted ATO-DPO trainer for the JSON Planner.

Expected input rows are produced by ``build_action_aware_dpo_pairs.py``:

    {
      "prompt": "... Planner state prompt ...",
      "chosen": "... preferred Planner output ...",
      "rejected": "... dispreferred Planner output ...",
      "chosen_score": 0.85,
      "rejected_score": 0.0,
      "delta_v": 0.85,
      "sample_weight": 0.85
    }

Compared with vanilla DPO, this trainer multiplies each per-example DPO loss by
`sample_weight`, which corresponds to the pair's comparison-signal gap after
clipping and training-set mean normalization.
"""

import argparse
import inspect
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
from datasets import Dataset

try:
    from trl import DPOConfig, DPOTrainer
except Exception as e:
    raise ImportError(
        "train_planner_ato_dpo.py requires trl. The project requirements pin trl==0.17.0."
    ) from e

try:
    from trl.trainer.dpo_trainer import DataCollatorForPreference
except Exception:
    from trl import DataCollatorForPreference

from dhcg.training import (
    apply_chat_template_to_prompt,
    build_lora_config,
    load_model,
    load_tokenizer,
    print_trainable_parameters,
    select_system_prompt,
    split_dataset,
    validate_args as validate_model_args,
)


def ensure_peft_tensor_parallel_compatibility() -> None:
    """Bridge a PEFT/Transformers TP API mismatch when loading old checkpoints.

    PEFT imports ``EmbeddingParallel`` while restoring an adapter, even when
    the adapter does not target embeddings. Some Transformers releases no
    longer export that symbol. ATO-DPO only targets projection layers, so a
    placeholder is sufficient and leaves the real Colwise/Rowwise TP paths
    untouched.
    """
    try:
        from transformers.integrations import tensor_parallel
    except Exception:
        return

    if hasattr(tensor_parallel, "EmbeddingParallel"):
        return

    class EmbeddingParallel:  # pragma: no cover - version compatibility shim
        pass

    tensor_parallel.EmbeddingParallel = EmbeddingParallel
    print("[Compat] Added missing transformers EmbeddingParallel placeholder for PEFT checkpoint loading.")


class DataCollatorForWeightedPreference(DataCollatorForPreference):
    """TRL's preference collator plus scalar fields used by ATO-DPO."""

    scalar_keys = [
        "sample_weight",
        "delta_v",
        "preference_margin",
        "chosen_score",
        "rejected_score",
        "chosen_task_score",
        "rejected_task_score",
        "chosen_total_tokens",
        "rejected_total_tokens",
    ]

    def torch_call(self, examples):
        batch = super().torch_call(examples)
        for key in self.scalar_keys:
            if key in examples[0]:
                batch[key] = torch.tensor(
                    [float(example.get(key, 0.0) or 0.0) for example in examples],
                    dtype=torch.float32,
                )
        return batch


class WeightedDPOTrainer(DPOTrainer):
    """DPOTrainer with ATO value-scaled per-example loss.

    ``sample_weight`` is normalized against a fixed training-set statistic,
    rather than the current micro-batch.  Per-micro-batch normalization makes
    every weight equal to one when batch size is one, and makes the result
    depend on the accidental composition of small batches.
    """

    def __init__(self, *args, normalize_sample_weights: bool = True,
                 sample_weight_normalizer: Optional[float] = None, **kwargs):
        self.normalize_sample_weights = bool(normalize_sample_weights)
        self.sample_weight_normalizer = sample_weight_normalizer
        self._warned_missing_sample_weight = False
        super().__init__(*args, **kwargs)

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        extra = [
            "sample_weight",
            "delta_v",
            "preference_margin",
            "chosen_score",
            "rejected_score",
            "chosen_task_score",
            "rejected_task_score",
            "chosen_total_tokens",
            "rejected_total_tokens",
        ]
        if self._signature_columns is None:
            self._signature_columns = []
        for key in extra:
            if key not in self._signature_columns:
                self._signature_columns.append(key)

    def _apply_ato_weights(self, losses: torch.Tensor, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if "sample_weight" not in batch:
            if not self._warned_missing_sample_weight:
                print("[Warning] sample_weight is missing from batch. Falling back to vanilla DPO loss.")
                self._warned_missing_sample_weight = True
            return losses, None

        weights = batch["sample_weight"].to(device=losses.device, dtype=losses.dtype)
        weights = torch.clamp(weights, min=0.0)
        if self.normalize_sample_weights:
            normalizer = float(self.sample_weight_normalizer or 1.0)
            weights = weights / max(normalizer, 1e-6)
        return losses * weights, weights.detach()

    def get_batch_loss_metrics(self, model, batch: Dict[str, Any], train_eval: str = "train"):
        metrics: Dict[str, Any] = {}
        model_output = self.concatenated_forward(model, batch)

        if "ref_chosen_logps" in batch and "ref_rejected_logps" in batch:
            ref_chosen_logps = batch["ref_chosen_logps"]
            ref_rejected_logps = batch["ref_rejected_logps"]
        else:
            ref_chosen_logps, ref_rejected_logps = self.compute_ref_log_probs(batch)

        losses, chosen_rewards, rejected_rewards = self.dpo_loss(
            model_output["chosen_logps"],
            model_output["rejected_logps"],
            ref_chosen_logps,
            ref_rejected_logps,
        )
        reward_accuracies = (chosen_rewards > rejected_rewards).float()

        if getattr(self.args, "rpo_alpha", None) is not None:
            losses = losses + self.args.rpo_alpha * model_output["nll_loss"]

        if getattr(self, "use_weighting", False):
            losses = losses * model_output["policy_weights"]

        losses, applied_weights = self._apply_ato_weights(losses, batch)

        if getattr(self, "aux_loss_enabled", False):
            losses = losses + self.aux_loss_coef * model_output["aux_loss"]

        prefix = "eval_" if train_eval == "eval" else ""
        metrics[f"{prefix}rewards/chosen"] = self.accelerator.gather_for_metrics(chosen_rewards).mean().item()
        metrics[f"{prefix}rewards/rejected"] = self.accelerator.gather_for_metrics(rejected_rewards).mean().item()
        metrics[f"{prefix}rewards/accuracies"] = self.accelerator.gather_for_metrics(reward_accuracies).mean().item()
        metrics[f"{prefix}rewards/margins"] = (
            self.accelerator.gather_for_metrics(chosen_rewards - rejected_rewards).mean().item()
        )
        metrics[f"{prefix}logps/chosen"] = (
            self.accelerator.gather_for_metrics(model_output["chosen_logps"]).detach().mean().item()
        )
        metrics[f"{prefix}logps/rejected"] = (
            self.accelerator.gather_for_metrics(model_output["rejected_logps"]).detach().mean().item()
        )
        if "mean_chosen_logits" in model_output:
            metrics[f"{prefix}logits/chosen"] = (
                self.accelerator.gather_for_metrics(model_output["mean_chosen_logits"]).detach().mean().item()
            )
        if "mean_rejected_logits" in model_output:
            metrics[f"{prefix}logits/rejected"] = (
                self.accelerator.gather_for_metrics(model_output["mean_rejected_logits"]).detach().mean().item()
            )

        if applied_weights is not None:
            gathered_weights = self.accelerator.gather_for_metrics(applied_weights)
            metrics[f"{prefix}ato/weight_mean"] = gathered_weights.mean().item()
            metrics[f"{prefix}ato/weight_max"] = gathered_weights.max().item()
            metrics[f"{prefix}ato/weight_min"] = gathered_weights.min().item()

        if "delta_v" in batch:
            delta_v = batch["delta_v"].to(device=losses.device, dtype=losses.dtype).detach()
            metrics[f"{prefix}ato/delta_v_mean"] = self.accelerator.gather_for_metrics(delta_v).mean().item()

        if getattr(self.args, "rpo_alpha", None) is not None and "nll_loss" in model_output:
            metrics[f"{prefix}nll_loss"] = (
                self.accelerator.gather_for_metrics(model_output["nll_loss"]).detach().mean().item()
            )
        if getattr(self, "aux_loss_enabled", False) and "aux_loss" in model_output:
            metrics[f"{prefix}aux_loss"] = (
                self.accelerator.gather_for_metrics(model_output["aux_loss"]).detach().mean().item()
            )

        return losses.mean(), metrics


def load_preference_file(path: str) -> List[Dict[str, Any]]:
    if path.endswith(".jsonl"):
        rows: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ["pairs", "data", "records"]:
                if isinstance(data.get(key), list):
                    return data[key]
        raise ValueError(f"JSON input does not contain a list: {path}")
    raise ValueError(f"Unsupported preference data format: {path}")


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def load_ato_preference_data(
    path: str,
    planner_output_format: str,
    min_score_margin: float,
    stage_filter: str,
    max_samples: Optional[int],
    min_sample_weight: float,
    max_sample_weight: float,
) -> List[Dict[str, Any]]:
    data = load_preference_file(path)
    if not isinstance(data, list):
        raise ValueError(f"Preference data must be a list, got: {type(data)}")

    allowed_stages = {
        x.strip().upper()
        for x in str(stage_filter or "").split(",")
        if x.strip()
    }

    rows: List[Dict[str, Any]] = []
    skipped = 0
    for item in data:
        if not isinstance(item, dict):
            skipped += 1
            continue

        prompt = str(item.get("prompt", "") or "").strip()
        chosen = str(item.get("chosen", "") or "").strip()
        rejected = str(item.get("rejected", "") or "").strip()
        stage = str(item.get("stage", "") or "").strip().upper()

        if allowed_stages and stage not in allowed_stages:
            skipped += 1
            continue

        chosen_score = as_float(item.get("chosen_score", item.get("chosen_reward", 0.0)), 0.0)
        rejected_score = as_float(item.get("rejected_score", item.get("rejected_reward", 0.0)), 0.0)
        delta_v = as_float(item.get("delta_v", chosen_score - rejected_score), chosen_score - rejected_score)

        # ``preference_margin`` records the action-specific comparison signal
        # that determines the chosen/rejected direction.
        preference_margin = as_float(
            item.get(
                "preference_margin",
                item.get("delta_v", chosen_score - rejected_score),
            ),
            chosen_score - rejected_score,
        )
        if preference_margin < min_score_margin:
            skipped += 1
            continue
        if not prompt or not chosen or not rejected or chosen == rejected:
            skipped += 1
            continue

        sample_weight = as_float(item.get("sample_weight", delta_v), delta_v)
        sample_weight = max(float(min_sample_weight), min(float(max_sample_weight), sample_weight))

        rows.append({
            "system_prompt": select_system_prompt(item, planner_output_format),
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "chosen_score": chosen_score,
            "rejected_score": rejected_score,
            "delta_v": float(delta_v),
            "preference_margin": float(preference_margin),
            "sample_weight": float(sample_weight),
            "chosen_task_score": as_float(item.get("chosen_task_score", 0.0), 0.0),
            "rejected_task_score": as_float(item.get("rejected_task_score", 0.0), 0.0),
            "chosen_total_tokens": as_float(item.get("chosen_total_tokens", 0.0), 0.0),
            "rejected_total_tokens": as_float(item.get("rejected_total_tokens", 0.0), 0.0),
            "stage": stage,
            "state_signature": str(item.get("state_signature", "") or ""),
            "dataset": str(item.get("dataset", "") or ""),
            "problem_id": str(item.get("problem_id", "") or ""),
        })

    if max_samples is not None and max_samples > 0:
        rows = rows[:max_samples]

    if not rows:
        raise ValueError(f"No valid ATO-DPO rows loaded from {path}. skipped={skipped}")

    stage_counts: Dict[str, int] = {}
    for row in rows:
        stage_counts[row["stage"]] = stage_counts.get(row["stage"], 0) + 1
    print(f"[Data] loaded={len(rows)}, skipped={skipped}, stage_counts={stage_counts}")
    return rows


def build_dataset(
    rows: List[Dict[str, Any]],
    tokenizer,
    apply_chat_template: bool,
    enable_thinking: bool,
    drop_overlength: bool = False,
    max_prompt_length: Optional[int] = None,
    max_completion_length: Optional[int] = None,
    max_length: Optional[int] = None,
) -> Dataset:
    formatted = []
    dropped_overlength = 0

    def count_tokens(text: str) -> int:
        return len(
            tokenizer(
                str(text or ""),
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]
        )

    for row in rows:
        prompt = row["prompt"]
        if apply_chat_template:
            prompt = apply_chat_template_to_prompt(
                tokenizer=tokenizer,
                system_prompt=row["system_prompt"],
                user_prompt=prompt,
                enable_thinking=enable_thinking,
            )

        if drop_overlength:
            prompt_len = count_tokens(prompt)
            chosen_len = count_tokens(row["chosen"])
            rejected_len = count_tokens(row["rejected"])

            too_long = False
            if max_prompt_length is not None and prompt_len > int(max_prompt_length):
                too_long = True
            if max_completion_length is not None:
                if chosen_len > int(max_completion_length) or rejected_len > int(max_completion_length):
                    too_long = True
            if max_length is not None:
                if prompt_len + chosen_len > int(max_length):
                    too_long = True
                if prompt_len + rejected_len > int(max_length):
                    too_long = True

            if too_long:
                dropped_overlength += 1
                continue

        formatted.append({
            "prompt": prompt,
            "chosen": row["chosen"],
            "rejected": row["rejected"],
            "chosen_score": float(row["chosen_score"]),
            "rejected_score": float(row["rejected_score"]),
            "delta_v": float(row["delta_v"]),
            "preference_margin": float(row["preference_margin"]),
            "sample_weight": float(row["sample_weight"]),
            "chosen_task_score": float(row["chosen_task_score"]),
            "rejected_task_score": float(row["rejected_task_score"]),
            "chosen_total_tokens": float(row["chosen_total_tokens"]),
            "rejected_total_tokens": float(row["rejected_total_tokens"]),
            "stage": row["stage"],
            "state_signature": row["state_signature"],
            "dataset": row["dataset"],
            "problem_id": row["problem_id"],
        })

    if drop_overlength:
        print(
            f"[Data] drop_overlength kept={len(formatted)} "
            f"dropped={dropped_overlength}"
        )

    if not formatted:
        raise ValueError(
            "No training rows left after overlength filtering. "
            "Increase --max_prompt_length/--max_length or remove --drop_overlength."
        )

    return Dataset.from_list(formatted)


def make_training_args_kwargs(args) -> Dict[str, Any]:
    kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        report_to=args.report_to,
        seed=args.seed,
        lr_scheduler_type=args.lr_scheduler_type,
        beta=args.beta,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        max_length=args.max_length,
        truncation_mode=args.truncation_mode,
        loss_type=args.loss_type,
    )

    if args.optim:
        kwargs["optim"] = args.optim

    if args.eval_ratio > 0:
        kwargs["eval_strategy"] = "steps"
        kwargs["eval_steps"] = args.eval_steps
    else:
        kwargs["eval_strategy"] = "no"

    sig = inspect.signature(DPOConfig.__init__)
    valid = set(sig.parameters.keys())
    if "eval_strategy" not in valid and "evaluation_strategy" in valid:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")

    return {k: v for k, v in kwargs.items() if k in valid and v is not None}


def build_training_args(args):
    return DPOConfig(**make_training_args_kwargs(args))


def build_weighted_dpo_trainer(
    model,
    tokenizer,
    training_args,
    train_dataset,
    eval_dataset,
    peft_config,
    args,
):
    collator = DataCollatorForWeightedPreference(pad_token_id=tokenizer.pad_token_id)
    trainer_sig = inspect.signature(DPOTrainer.__init__)
    trainer_params = set(trainer_sig.parameters.keys())

    sample_weight_normalizer = 1.0
    if args.normalize_sample_weights:
        train_weights = [float(x["sample_weight"]) for x in train_dataset]
        sample_weight_normalizer = sum(train_weights) / max(len(train_weights), 1)
        print(
            "[ATO] Normalizing sample weights by train-set mean "
            f"({sample_weight_normalizer:.6f}); not by micro-batch."
        )

    kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "data_collator": collator,
        "normalize_sample_weights": bool(args.normalize_sample_weights),
        "sample_weight_normalizer": sample_weight_normalizer,
    }

    if eval_dataset is not None:
        kwargs["eval_dataset"] = eval_dataset

    if peft_config is not None:
        kwargs["peft_config"] = peft_config

    if "processing_class" in trainer_params:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        kwargs["tokenizer"] = tokenizer

    return WeightedDPOTrainer(**kwargs)


def parse_args():
    parser = argparse.ArgumentParser(
        description="ATO value-scaled LoRA-DPO training for the hierarchical Planner."
    )
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--preference_data", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Resume Trainer state from a checkpoint directory. Restores the LoRA "
            "adapter, optimizer, scheduler, RNG state, and global step."
        ),
    )

    parser.add_argument("--planner_output_format", type=str, default="json", choices=["text", "json"])
    parser.add_argument("--stage_filter", type=str, default="")
    parser.add_argument("--min_score_margin", type=float, default=1e-8)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--min_sample_weight", type=float, default=0.0)
    parser.add_argument("--max_sample_weight", type=float, default=10.0)
    parser.add_argument(
        "--normalize_sample_weights",
        action="store_true",
        default=True,
        help="Normalize ATO weights once by their training-set mean (recommended).",
    )
    parser.add_argument(
        "--no_normalize_sample_weights",
        action="store_false",
        dest="normalize_sample_weights",
        help="Use the clipped absolute ATO weights without normalization.",
    )
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--loss_type", type=str, default="sigmoid")

    parser.add_argument("--max_prompt_length", type=int, default=8192)
    parser.add_argument("--max_completion_length", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=10240)
    parser.add_argument("--truncation_mode", type=str, default="keep_end", choices=["keep_end", "keep_start"])
    parser.add_argument(
        "--drop_overlength",
        action="store_true",
        help=(
            "Drop preference rows whose tokenized prompt/completions exceed "
            "max_prompt_length, max_completion_length, or max_length instead of "
            "letting TRL truncate them."
        ),
    )

    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--eval_ratio", type=float, default=0.0)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--report_to", type=str, default="none")
    parser.add_argument("--optim", type=str, default=None)

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--use_flash_attention_2", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--load_in_8bit", action="store_true")

    parser.add_argument("--apply_chat_template", action="store_true", default=True)
    parser.add_argument("--no_apply_chat_template", action="store_false", dest="apply_chat_template")
    parser.add_argument("--enable_thinking", action="store_true")

    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    validate_model_args(args)
    os.makedirs(args.output_dir, exist_ok=True)
    ensure_peft_tensor_parallel_compatibility()

    print("[Config]")
    print(json.dumps(vars(args), ensure_ascii=False, indent=2))

    tokenizer = load_tokenizer(args.model_name_or_path)
    rows = load_ato_preference_data(
        path=args.preference_data,
        planner_output_format=args.planner_output_format,
        min_score_margin=args.min_score_margin,
        stage_filter=args.stage_filter,
        max_samples=args.max_samples,
        min_sample_weight=args.min_sample_weight,
        max_sample_weight=args.max_sample_weight,
    )

    dataset = build_dataset(
        rows=rows,
        tokenizer=tokenizer,
        apply_chat_template=args.apply_chat_template,
        enable_thinking=args.enable_thinking,
        drop_overlength=args.drop_overlength,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        max_length=args.max_length,
    )
    train_dataset, eval_dataset = split_dataset(dataset, args.eval_ratio, args.seed)

    print(f"[Dataset] train={len(train_dataset)} eval={len(eval_dataset) if eval_dataset is not None else 0}")
    ex = train_dataset[0]
    print("[Dataset example]")
    print(json.dumps({
        "prompt": ex["prompt"][:1200],
        "chosen": ex["chosen"][:1200],
        "rejected": ex["rejected"][:1200],
        "chosen_score": ex.get("chosen_score"),
        "rejected_score": ex.get("rejected_score"),
        "delta_v": ex.get("delta_v"),
        "preference_margin": ex.get("preference_margin"),
        "sample_weight": ex.get("sample_weight"),
        "stage": ex.get("stage"),
        "dataset": ex.get("dataset"),
        "problem_id": ex.get("problem_id"),
    }, ensure_ascii=False, indent=2))

    model = load_model(args)
    peft_config = build_lora_config(args)
    training_args = build_training_args(args)

    trainer = build_weighted_dpo_trainer(
        model=model,
        tokenizer=tokenizer,
        training_args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        args=args,
    )
    print_trainable_parameters(trainer.model)

    if args.resume_from_checkpoint:
        print(f"[Train] resume weighted ATO-DPO from: {args.resume_from_checkpoint}")
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    else:
        print("[Train] start weighted ATO-DPO")
        trainer.train()

    print("[Save] saving adapter/model and tokenizer")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    with open(os.path.join(args.output_dir, "ato_dpo_train_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print(f"[Done] saved to {args.output_dir}")


if __name__ == "__main__":
    main()
