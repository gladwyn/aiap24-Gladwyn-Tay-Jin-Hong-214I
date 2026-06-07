"""
log.py
------
Centralised logging configuration for the MoveEasy ML pipeline.
Call setup_logging() once at the start of main.py.
"""

import json
import logging


def setup_logging(log_file: str = "ml_experiments.log", level: str = "INFO") -> None:
    """
    Configure root logger to write structured records to both a log file
    and the console.

    Parameters
    ----------
    log_file : str
        Path to the output log file.
    level : str
        Logging level string, e.g. "INFO", "DEBUG".
    """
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
    """
    Write a structured experiment record (params + metrics) to the log.

    Parameters
    ----------
    hyperparameters : dict
        Model and pipeline configuration used for this run.
    evaluation_results : dict
        Metric name → value mapping.
    """
    logger = logging.getLogger(__name__)
    logger.info(f"EXPERIMENT START - Parameters: {json.dumps(hyperparameters)}")
    logger.info(f"EXPERIMENT END   - Results:    {json.dumps(evaluation_results)}")
