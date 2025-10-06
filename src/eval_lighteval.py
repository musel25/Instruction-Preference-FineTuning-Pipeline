import argparse
from loguru import logger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="Path or HF ID of model")
    parser.add_argument("--tasks", nargs="+", default=["mmlu"])
    parser.add_argument("--config", default=None, help="Optional LightEval config path")
    args = parser.parse_args()

    try:
        from lighteval import run
    except Exception as e:
        logger.error("LightEval not installed. Please `pip install lighteval`. Error: {}", e)
        return

    logger.info("Running LightEval tasks: {}", args.tasks)
    # This is a minimal, generic entrypoint; adjust to your setup
    run(model=args.model, tasks=args.tasks, config=args.config)


if __name__ == "__main__":
    main()

