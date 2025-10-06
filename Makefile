PY=python3

.PHONY: sft dpo orpo eval-lm-eval build docker-run

sft:
	$(PY) -m src.train_sft

sft-dolly:
	$(PY) -m src.train_sft data=dolly15k

dpo:
	$(PY) -m src.train_preference stage=dpo data=pref_example train=dpo_default

orpo:
	$(PY) -m src.train_preference stage=orpo data=pref_example train=orpo_default

eval-lm-eval:
	$(PY) -m src.eval_lm_harness $(MODEL) $(TASKS)

build:
	docker build -t ipft:latest .

docker-run:
	docker run --gpus all --rm -it -v $(PWD):/app ipft:latest bash
