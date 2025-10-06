import argparse
from loguru import logger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="Path or HF ID of model")
    parser.add_argument("tasks", nargs="+", help="List of lm-eval tasks, e.g., hellaswag arc_easy")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--batch_size", default="8")
    parser.add_argument("--limit", default=None, help="Limit number of examples per task")
    args = parser.parse_args()

    try:
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM
    except Exception as e:
        logger.error("lm-eval-harness not installed. Please `pip install lm-eval`. Error: {}", e)
        return

    model = HFLM(pretrained=args.model, dtype=args.dtype)
    tasks = args.tasks
    logger.info("Running lm-eval tasks: {}", tasks)
    results = evaluator.simple_evaluate(model=model, tasks=tasks, batch_size=args.batch_size, limit=args.limit)
    logger.info("Results: {}", results)


if __name__ == "__main__":
    main()

