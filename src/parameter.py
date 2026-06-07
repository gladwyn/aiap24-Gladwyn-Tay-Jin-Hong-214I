"""
parameter.py
------------
Loads and validates the pipeline configuration from config.json.
"""

import json
import logging
import os

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.json") -> dict:
    """
    Read config.json and return the parsed dictionary.

    Parameters
    ----------
    config_path : str
        Path to the configuration file. Defaults to config.json in the
        working directory (i.e., the project root when run via run.sh).

    Returns
    -------
    dict
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found at '{config_path}'. "
            "Ensure config.json exists at the project root."
        )

    with open(config_path, "r") as f:
        config = json.load(f)

    logger.info(f"Loaded config from: {config_path}")
    _validate(config)
    return config


def _validate(config: dict) -> None:
    """Raise KeyError if required top-level keys are missing."""
    required = ["data", "preprocessing", "model", "logging"]
    for key in required:
        if key not in config:
            raise KeyError(f"Missing required config section: '{key}'")
