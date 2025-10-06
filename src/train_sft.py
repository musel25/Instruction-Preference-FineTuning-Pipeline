import os
from typing import Optional

import hydra
from omegaconf import DictConfig, OmegaConf
from loguru import logger

from datasets import load_dataset
from transformers import AutoTokenizer
from trl import SFTTrainer, DataCollatorForLanguageModeling

from .utils import (
    load_model,
    load_tokenizer,
    maybe_apply_lora,
    prepare_for_qlora,
    LoraSettings,
    QuantizationSettings,
    training_args_from_cfg,
)


def build_sft_trainer(cfg: DictConfig):
    model_name = cfg.model.name

    # Tokenizer
    tokenizer = load_tokenizer(model_name, trust_remote_code=cfg.model.trust_remote_code)

    # Quantization + model
    quant = QuantizationSettings(
        qlora=cfg.lora.qlora,
        load_in_4bit=cfg.quant.load_in_4bit,
        load_in_8bit=cfg.quant.load_in_8bit,
        bnb_4bit_compute_dtype=cfg.quant.bnb_4bit_compute_dtype,
        bnb_4bit_quant_type=cfg.quant.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.quant.bnb_4bit_use_double_quant,
    )

    model = load_model(
        model_name=model_name,
        quant=quant,
        torch_dtype=cfg.model.torch_dtype,
        device_map=cfg.runtime.device_map,
        trust_remote_code=cfg.model.trust_remote_code,
    )

    if cfg.lora.enabled:
        if cfg.lora.qlora:
            model = prepare_for_qlora(model)
        lora = LoraSettings(
            enabled=True,
            r=cfg.lora.r,
            lora_alpha=cfg.lora.lora_alpha,
            lora_dropout=cfg.lora.lora_dropout,
            target_modules=list(cfg.lora.target_modules) if cfg.lora.target_modules else None,
        )
        model = maybe_apply_lora(model, lora)

    # Dataset
    if cfg.data.loader == "hf":
        dataset = load_dataset(cfg.data.path, cfg.data.name or None, split=cfg.data.split)
    elif cfg.data.loader == "jsonl":
        dataset = load_dataset("json", data_files=cfg.data.path, split="train")
    else:
        raise ValueError(f"Unsupported data.loader: {cfg.data.loader}")

    # Format function
    text_field = cfg.data.text_field

    if getattr(cfg.data, "format", None) == "dolly":
        def format_example(ex):
            instr = (ex.get("instruction") or "").strip()
            inp = (ex.get("input") or ex.get("context") or "").strip()
            resp = (ex.get("output") or ex.get("response") or "").strip()
            prompt = instr if not inp else f"{instr}\n\nInput:\n{inp}"
            text = f"Instruction: {prompt}\n\nResponse: {resp}"
            return {"text": text}
        keep_cols = {text_field}
        remove_cols = [c for c in dataset.column_names if c not in keep_cols]
        dataset = dataset.map(format_example, remove_columns=remove_cols, desc="formatting dolly")
    else:
        def format_example(ex):
            return {"text": ex[text_field]}
        dataset = dataset.map(format_example, remove_columns=[c for c in dataset.column_names if c != text_field], desc="formatting")

    # Training args
    train_args = training_args_from_cfg(dict(cfg.train))

    # Trainer
    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        args=train_args,
        packing=cfg.train.get("packing", False),
        max_seq_length=cfg.train.get("max_seq_length", 2048),
        data_collator=collator,
    )
    return trainer


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    logger.info("Starting SFT with config:\n" + OmegaConf.to_yaml(cfg))

    # Logging integrations
    report_to = []
    if cfg.logging.wandb.enabled:
        os.environ.setdefault("WANDB_PROJECT", cfg.logging.wandb.project)
        if cfg.logging.wandb.entity:
            os.environ.setdefault("WANDB_ENTITY", cfg.logging.wandb.entity)
        report_to.append("wandb")
    if cfg.logging.mlflow.enabled:
        if cfg.logging.mlflow.tracking_uri:
            os.environ.setdefault("MLFLOW_TRACKING_URI", cfg.logging.mlflow.tracking_uri)
        if cfg.logging.mlflow.experiment_name:
            os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", cfg.logging.mlflow.experiment_name)
        report_to.append("mlflow")
    cfg.train.report_to = report_to

    # Distributed setup mapping into TrainingArguments
    if cfg.dist.backend == "deepspeed":
        cfg.train.deepspeed = cfg.dist.deepspeed_config
    elif cfg.dist.backend == "fsdp":
        cfg.train.fsdp = cfg.dist.fsdp_policy.fsdp
        cfg.train.fsdp_config = dict(cfg.dist.fsdp_policy.fsdp_config)

    trainer = build_sft_trainer(cfg)
    logger.info("Training...")
    trainer.train()
    logger.info("Saving model...")
    trainer.save_model()
    if hasattr(trainer, "tokenizer") and trainer.tokenizer is not None:
        trainer.tokenizer.save_pretrained(trainer.args.output_dir)
    logger.info("Done.")


if __name__ == "__main__":
    main()
