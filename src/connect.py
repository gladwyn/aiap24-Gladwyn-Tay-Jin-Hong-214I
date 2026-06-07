"""
connect.py
----------
Handles database connection and raw data loading from delivery.db.
"""

import sqlite3
import pandas as pd
import logging

logger = logging.getLogger(__name__)


def load_data(db_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Connect to the SQLite database and load feedback and delivery tables.

    Parameters
    ----------
    db_path : str
        Relative or absolute path to the delivery.db file.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (df_feedback, df_delivery)
    """
    logger.info(f"Connecting to database at: {db_path}")
    try:
        conn = sqlite3.connect(db_path)
        df_feedback = pd.read_sql_query("SELECT * FROM feedback", conn)
        df_delivery = pd.read_sql_query("SELECT * FROM deliveries", conn)
        conn.close()
        logger.info(
            f"Loaded {len(df_delivery)} delivery records and "
            f"{len(df_feedback)} feedback records."
        )
        return df_feedback, df_delivery
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        raise
