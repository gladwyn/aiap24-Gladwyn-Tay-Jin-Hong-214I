"""
preprocessing.py
----------------
Data cleaning, feature engineering, and train/test splitting
for the MoveEasy delivery rating prediction pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import logging

logger = logging.getLogger(__name__)


class Preprocessor:
    """
    End-to-end preprocessing pipeline for MoveEasy delivery data.

    Steps
    -----
    1. Merge feedback and delivery tables on delivery_id.
    2. Standardise categorical values (typo corrections, casing).
    3. Impute missing values.
    4. Engineer datetime-derived features.
    5. One-hot encode categorical columns.
    6. Drop irrelevant or leaky columns.
    7. Split into train/test sets.
    """

    # Known typo mappings
    BRANCH_MAPPING = {
        "Noth": "North",
        "Cnetral": "Central",
    }
    PARCEL_MAPPING = {
        "over-sized": "oversized",
        "Fragile ": "fragile",
        "refrig.": "refrigerated",
    }

    def __init__(self, config: dict):
        """
        Parameters
        ----------
        config : dict
            Preprocessing section of config.json.
        """
        self.test_size = config.get("test_size", 0.3)
        self.random_state = config.get("random_state", 42)
        self.target = config.get("target", "rating")
        self.drop_columns = config.get(
            "drop_columns",
            ["recipient_postal_code", "comment", "feedback_datetime"],
        )
        self.categorical_fill = config.get(
            "categorical_fill", ["payment_method", "vehicle_type"]
        )
        self.numerical_fill = config.get(
            "numerical_fill",
            ["parcel_weight_kg", "parcel_value_sgd", "num_stops_on_route",
             "driver_experience_months"],
        )
        self.encode_columns = config.get(
            "encode_columns",
            ["parcel_category", "vehicle_type", "branch",
             "delivery_priority", "payment_method"],
        )

    def _merge(self, df_feedback: pd.DataFrame, df_delivery: pd.DataFrame) -> pd.DataFrame:
        """Left-join deliveries with feedback on delivery_id."""
        merged = pd.merge(df_delivery, df_feedback, on="delivery_id", how="left")
        logger.info(f"Merged dataframe shape: {merged.shape}")
        return merged

    def _standardise(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fix typos and normalise casing for categorical columns."""
        df = df.copy()
        df["vehicle_type"] = df["vehicle_type"].str.strip()
        df["branch"] = df["branch"].str.strip().replace(self.BRANCH_MAPPING)
        df["parcel_category"] = df["parcel_category"].replace(self.PARCEL_MAPPING)

        for col in ["parcel_category", "vehicle_type", "branch"]:
            if col in df.columns:
                df[col] = df[col].str.upper()

        logger.info("Standardised categorical values.")
        return df

    def _drop_ids_and_irrelevant(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop ID columns, explicitly listed columns, and datetime columns."""
        df = df.loc[:, ~df.columns.str.contains("_id", case=False)]
        df = df.drop(columns=self.drop_columns, errors="ignore")
        df = df.drop(
            columns=df.columns[df.columns.str.contains("datetime", case=False)],
            errors="ignore",
        )
        logger.info(f"Columns after dropping: {list(df.columns)}")
        return df

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values: mode for categoricals, mean for numericals."""
        df = df.copy()

        # Drop rows where target is missing
        if self.target in df.columns:
            before = len(df)
            df = df.dropna(subset=[self.target])
            logger.info(f"Dropped {before - len(df)} rows with missing target.")

        for col in self.categorical_fill:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mode()[0])

        for col in self.numerical_fill:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                df[col] = df[col].fillna(df[col].mean())

        logger.info("Imputed missing values.")
        return df

    def _engineer_features(self, df: pd.DataFrame, raw_delivery: pd.DataFrame) -> pd.DataFrame:
        """
        Create domain-relevant features from datetime columns before they are dropped.

        New features
        ------------
        - delay_minutes : actual delivery time minus promised delivery time (positive = late)
        - pickup_to_delivery_hours : total time from pickup to delivery
        - is_late : binary flag, 1 if delivery was late
        """
        df = df.copy()

        # Work on the raw delivery frame which still has datetime cols
        dt_cols = ["pickup_datetime", "promised_delivery_datetime", "delivery_datetime"]
        temp = raw_delivery[["delivery_id"] + dt_cols].copy()
        for col in dt_cols:
            temp[col] = pd.to_datetime(temp[col], errors="coerce")

        temp["delay_minutes"] = (
            (temp["delivery_datetime"] - temp["promised_delivery_datetime"])
            .dt.total_seconds()
            .div(60)
        )
        temp["pickup_to_delivery_hours"] = (
            (temp["delivery_datetime"] - temp["pickup_datetime"])
            .dt.total_seconds()
            .div(3600)
        )
        temp["is_late"] = (temp["delay_minutes"] > 0).astype(int)

        feature_map = temp.set_index("delivery_id")[
            ["delay_minutes", "pickup_to_delivery_hours", "is_late"]
        ]

        # Re-attach delivery_id temporarily if present in df
        if "delivery_id" in df.columns:
            df = df.join(feature_map, on="delivery_id", how="left")
        else:
            df = df.reset_index(drop=True)

        # Clip extreme delay values
        if "delay_minutes" in df.columns:
            df["delay_minutes"] = df["delay_minutes"].clip(-1440, 1440)
            df["pickup_to_delivery_hours"] = df["pickup_to_delivery_hours"].clip(0, 72)

        logger.info("Engineered datetime-based features: delay_minutes, pickup_to_delivery_hours, is_late.")
        return df

    def _encode(self, df: pd.DataFrame) -> pd.DataFrame:
        """One-hot encode specified categorical columns."""
        cols_present = [c for c in self.encode_columns if c in df.columns]
        df = pd.get_dummies(df, columns=cols_present, dtype=int)
        logger.info(f"One-hot encoded: {cols_present}")
        return df

    def fit_transform(
        self, df_feedback: pd.DataFrame, df_delivery: pd.DataFrame
    ) -> tuple:
        """
        Run the full preprocessing pipeline and return train/test splits.

        Returns
        -------
        X_train, X_test, y_train, y_test
        """
        # Keep raw delivery for feature engineering before datetime cols are dropped
        raw_delivery = df_delivery.copy()

        df = self._merge(df_feedback, df_delivery)
        df = self._standardise(df)
        df = self._engineer_features(df, raw_delivery)
        df = self._drop_ids_and_irrelevant(df)
        df = self._impute(df)
        df = self._encode(df)

        X = df.drop(columns=[self.target])
        y = df[self.target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
        )
        logger.info(
            f"Train size: {len(X_train)}, Test size: {len(X_test)}, "
            f"Features: {X_train.shape[1]}"
        )
        return X_train, X_test, y_train, y_test
