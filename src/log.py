

import json
import logging


def setup_logging(log_file: str = "ml_experiments.log", level: str = "INFO") -> None:

    numeric_level = getattr(logging, level.upper(), logging.INFO)

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_file, mode="a"),
            logging.StreamHandler(),
        ],
    )
    logging.info(f"Logging initialised → {log_file} (level={level})")


def log_experiment(hyperparameters: dict, evaluation_results: dict) -> None:
    logger = logging.getLogger(__name__)
    logger.info(f"EXPERIMENT START - Parameters: {json.dumps(hyperparameters)}")
    logger.info(f"EXPERIMENT END   - Results:    {json.dumps(evaluation_results)}")
