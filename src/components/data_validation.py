import sys

import pandas as pd

from src.components.data_transformation import FINAL_FEATURES
from src.exception import CustomException
from src.logger import logging

ENGINEERED = {"ext_mean", "credit_to_goods", "annuity_to_credit", "active_share"}
REQUIRED = (set(FINAL_FEATURES) - ENGINEERED) | {
    "SK_ID_CURR", "TARGET", "AMT_CREDIT", "bureau_credit_count"}


class DataValidation:
    def validate(self, path):
        try:
            df = pd.read_csv(path)

            missing = REQUIRED - set(df.columns)
            if missing:
                raise ValueError(f"Missing columns: {sorted(missing)}")

            errors = []
            if df.empty:
                errors.append("Dataset is empty")
            if df["SK_ID_CURR"].duplicated().any():
                errors.append("Duplicate SK_ID_CURR values")
            if not df["TARGET"].isin([0, 1]).all():
                errors.append("TARGET must be 0 or 1")

            for col in ["AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]:
                if (df[col].dropna() <= 0).any():
                    errors.append(f"{col} has zero or negative values")

            for col in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
                if not df[col].dropna().between(0, 1).all():
                    errors.append(f"{col} is outside 0 to 1")

            if errors:
                raise ValueError("; ".join(errors))

            logging.info(f"Validation passed: {path}")

        except Exception as e:
            raise CustomException(e, sys)