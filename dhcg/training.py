"""Model, tokenizer, and LoRA helpers used by ATO-DPO training."""

import inspect
import os
from typing import Any, Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import LoraConfig, prepare_model_for_kbit_training
except ImportError:
    LoraConfig = None
    prepare_model_for_kbit_training = None

from .planner_prompts import PLANNER_SYSTEM_PROMPT


TEXT_PLANNER_SYSTEM_PROMPT = (
    "You are a plain-text planner. Follow the requested output format exactly."
)


def select_system_prompt(item: Dict[str, Any], planner_output_format: str) -> str:
    explicit = str(item.get("system_prompt", "") or "").strip()
    if explicit:
        return explicit
    return PLANNER_SYSTEM_PROMPT if planner_output_format == "json" else TEXT_PLANNER_SYSTEM_PROMPT


def load_tokenizer(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        use_fast=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def apply_chat_template_to_prompt(
    tokenizer,
    system_prompt: str,
    user_prompt: str,
    enable_thinking: bool = False,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    except Exception:
        pass
    return f"System:\n{system_prompt}\n\nUser:\n{user_prompt}\n\nAssistant:\n"


def split_dataset(dataset, eval_ratio: float, seed: int):
    if eval_ratio <= 0 or len(dataset) < 2:
        return dataset, None
    split = dataset.train_test_split(test_size=eval_ratio, seed=seed)
    return split["train"], split["test"]


def _torch_dtype(args):
    if args.bf16 and args.fp16:
        raise ValueError("Do not enable both --bf16 and --fp16.")
    if args.bf16:
        return torch.bfloat16
    if args.fp16:
        return torch.float16
    return torch.float32


def _model_kwargs(args) -> Dict[str, Any]:
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is not None and torch.cuda.is_available():
        torch.cuda.set_device(int(local_rank))
    kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": _torch_dtype(args),
        "device_map": {"": int(local_rank)} if local_rank is not None else "auto",
    }
    if args.use_flash_attention_2:
        kwargs["attn_implementation"] = "flash_attention_2"
    if args.load_in_4bit:
        kwargs["load_in_4bit"] = True
    if args.load_in_8bit:
        kwargs["load_in_8bit"] = True
    return kwargs


def _enable_memory_options(model, args):
    model.config.use_cache = False
    if args.gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
    return model


def _prepare_kbit(model, args):
    if not (args.load_in_4bit or args.load_in_8bit):
        return model
    if prepare_model_for_kbit_training is None:
        raise ImportError("peft is required for 4-bit or 8-bit LoRA training.")
    kwargs = {"use_gradient_checkpointing": args.gradient_checkpointing}
    if "gradient_checkpointing_kwargs" in inspect.signature(
        prepare_model_for_kbit_training
    ).parameters:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return prepare_model_for_kbit_training(model, **kwargs)


def _load_base_model(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        **_model_kwargs(args),
    )
    return _enable_memory_options(model, args)


def load_model(args):
    return _prepare_kbit(_load_base_model(args), args)


def print_trainable_parameters(model) -> None:
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    ratio = 100.0 * trainable / total if total else 0.0
    print(f"[Params] trainable={trainable:,} total={total:,} ratio={ratio:.4f}%")


def build_lora_config(args):
    if LoraConfig is None:
        raise ImportError("peft is required for LoRA training.")
    targets = [item.strip() for item in args.lora_target_modules.split(",") if item.strip()]
    return LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )


def validate_args(args) -> None:
    if args.bf16 and args.fp16:
        raise ValueError("Do not pass both --bf16 and --fp16.")
    if not 0 <= args.eval_ratio < 1:
        raise ValueError("--eval_ratio must be in [0, 1).")
