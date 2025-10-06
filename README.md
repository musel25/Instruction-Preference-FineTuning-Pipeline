# Instruction & Preference Fine-Tuning Pipeline (Mistral 3B)

Reproducible Hydra-based pipeline for:
- Stage A: Supervised Fine-Tuning (SFT) with optional LoRA/QLoRA
- Stage B: Preference Alignment with DPO or ORPO
- Eval: LightEval or lm-evaluation-harness
- Infra: Hydra configs, DeepSpeed/FSDP, W&B/MLflow, Docker

Note: Set `conf/model/mistral3b.yaml:name` to your actual 3B Mistral-compatible checkpoint on Hugging Face. Ensure you have access and the correct token if gated.

## Quickstart

- Python env: `pip install -r requirements.txt`
- Prepare data:
  - SFT JSONL: `data/sft_train.jsonl` with objects: `{ "text": "<prompt + response>" }`
  - Preference JSONL: `data/pref_train.jsonl` with objects: `{ "prompt": "...", "chosen": "...", "rejected": "..." }`
- Set tokens/keys in environment or `.env` (see `.env.example`).

### SFT

- Base full-precision:
  `python -m src.train_sft`

- With LoRA:
  `python -m src.train_sft lora=lora`

- With QLoRA (4-bit):
  `python -m src.train_sft lora=qlora quant=none`

- With DeepSpeed ZeRO-3:
  `python -m src.train_sft dist=deepspeed_zero3`

- With FSDP:
  `python -m src.train_sft dist=fsdp`

Switch or extend data via `data=...` and hyperparams via `train=...`.

Using Dolly-15k (HF):
- Run with Dolly-15k mapping: `python -m src.train_sft data=dolly15k`
- This maps Dolly fields to a single `text` field internally, similar to your `map_dolly_like.py`.

### Preference Alignment (DPO/ORPO)

- DPO:
  `python -m src.train_preference stage=dpo data=pref_example train=dpo_default`

- ORPO:
  `python -m src.train_preference stage=orpo data=pref_example train=orpo_default`

LoRA/QLoRA and dist options apply similarly: e.g., `lora=lora` or `lora=qlora`, `dist=deepspeed_zero3`.

### Evaluation

- lm-eval-harness:
  `pip install lm-eval`
  `python -m src.eval_lm_harness <MODEL_OR_PATH> hellaswag arc_easy`

- LightEval:
  `pip install lighteval`
  `python -m src.eval_lighteval <MODEL_OR_PATH> --tasks mmlu`

### Hydra Configs

- `conf/config.yaml` controls defaults via `defaults:` list.
- Groups:
  - `stage`: `sft`, `dpo`, `orpo`
  - `model`: `mistral3b`
  - `data`: `sft_example`, `pref_example`
  - `train`: `sft_default`, `dpo_default`, `orpo_default`
  - `lora`: `none`, `lora`, `qlora`
  - `quant`: `none`
  - `dist`: `none`, `deepspeed_zero3`, `fsdp`
  - `logging`: `off`, `wandb`, `mlflow`

`dist=deepspeed_zero3` wires `conf/deepspeed/zero3.json` into TrainingArguments. `dist=fsdp` wires FSDP flags; adjust `transform_layer_cls_to_wrap` as needed per model.

### Logging

- W&B: `logging=wandb` and set `WANDB_API_KEY`, optional `WANDB_ENTITY`.
- MLflow: `logging=mlflow` and ensure `MLFLOW_TRACKING_URI` is reachable.

### Docker

- Build: `docker build -t ipft:latest .`
- Run: `docker run --gpus all -it --rm -v $PWD:/app ipft:latest bash`

### Tips

- For gated HF models set `HUGGING_FACE_HUB_TOKEN`.
- If you truly require a 3B Mistral variant, set `conf/model/mistral3b.yaml:name` to that specific repo ID (verify availability on Hugging Face). Otherwise, any Mistral-architecture model works similarly.
- For larger context windows or FlashAttention kernels, ensure your CUDA/Triton stack supports them.

## Structure

- `src/train_sft.py` — SFT entrypoint
- `src/train_preference.py` — DPO/ORPO entrypoint
- `src/utils.py` — model/tokenizer loading, LoRA/QLoRA helpers, TrainingArguments
- `conf/` — Hydra configs (stage/model/data/train/lora/quant/runtime/dist/logging)
- `conf/deepspeed/zero3.json` — DeepSpeed config
- `src/eval_*` — evaluation helpers
- `Dockerfile`, `Makefile`, `requirements.txt`

## Reproducibility

- Hydra configs capture all hyperparams and infra knobs.
- Track runs with W&B/MLflow for metadata and artifacts.
- Pin requirements as desired for stricter reproducibility.
