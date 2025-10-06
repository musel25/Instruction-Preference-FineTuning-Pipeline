import os
from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from loguru import logger


@dataclass
class LoraSettings:
    enabled: bool = False
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: Optional[list] = None


@dataclass
class QuantizationSettings:
    qlora: bool = False
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True


def _dtype_from_str(name: str):
    name = name.lower()
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype string: {name}")


def load_tokenizer(model_name: str, trust_remote_code: bool = True):
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_model(
    model_name: str,
    quant: QuantizationSettings,
    torch_dtype: Optional[str] = None,
    device_map: Optional[str] = "auto",
    trust_remote_code: bool = True,
):
    bnb_cfg = None
    dtype = _dtype_from_str(torch_dtype) if isinstance(torch_dtype, str) else torch_dtype

    if quant.qlora or quant.load_in_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=_dtype_from_str(quant.bnb_4bit_compute_dtype),
            bnb_4bit_quant_type=quant.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=quant.bnb_4bit_use_double_quant,
        )
        logger.info("Loading model in 4-bit (QLoRA)")
    elif quant.load_in_8bit:
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
        logger.info("Loading model in 8-bit")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_cfg,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )
    return model


def maybe_apply_lora(model, lora: LoraSettings):
    if not lora.enabled:
        return model
    target_modules = lora.target_modules or [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    cfg = LoraConfig(
        r=lora.r,
        lora_alpha=lora.lora_alpha,
        lora_dropout=lora.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    logger.info("Applying LoRA to model")
    return get_peft_model(model, cfg)


def prepare_for_qlora(model):
    logger.info("Preparing model for k-bit training (QLoRA)")
    return prepare_model_for_kbit_training(model)


def env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.lower() in {"1", "true", "yes", "on"}


def training_args_from_cfg(cfg: Dict[str, Any]):
    from transformers import TrainingArguments

    out_dir = cfg.get("output_dir", "outputs/sft")
    logging_dir = cfg.get("logging_dir", os.path.join(out_dir, "logs"))
    report_to = cfg.get("report_to", [])
    if isinstance(report_to, str):
        report_to = [report_to]

    args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=cfg.get("num_train_epochs", 3),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 2),
        per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 4),
        learning_rate=cfg.get("learning_rate", 2e-5),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=cfg.get("warmup_ratio", 0.03),
        weight_decay=cfg.get("weight_decay", 0.0),
        max_grad_norm=cfg.get("max_grad_norm", 1.0),
        logging_steps=cfg.get("logging_steps", 10),
        save_steps=cfg.get("save_steps", 500),
        save_total_limit=cfg.get("save_total_limit", 2),
        evaluation_strategy=cfg.get("evaluation_strategy", "no"),
        eval_steps=cfg.get("eval_steps", 500),
        report_to=report_to,
        bf16=cfg.get("bf16", False),
        fp16=cfg.get("fp16", False),
        logging_dir=logging_dir,
        deepspeed=cfg.get("deepspeed", None),
        fsdp=cfg.get("fsdp", None),
        fsdp_config=cfg.get("fsdp_config", None),
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        ddp_find_unused_parameters=cfg.get("ddp_find_unused_parameters", False),
    )
    return args

