import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.components.data_ingestion import DataIngestion
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object
from src.woe import WoETransformer

TARGET = "TARGET"

FINAL_FEATURES = [
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "ext_mean",
    "credit_to_goods", "annuity_to_credit", "AMT_GOODS_PRICE", "AMT_ANNUITY",
    "active_credit_count", "active_share", "debt_to_credit_ratio",
    "max_days_overdue", "most_recent_credit_day",
    "DAYS_EMPLOYED", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH",
    "DAYS_LAST_PHONE_CHANGE", "OWN_CAR_AGE",
    "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE", "OCCUPATION_TYPE",
    "ORGANIZATION_TYPE", "REGION_RATING_CLIENT_W_CITY",
    "REG_CITY_NOT_LIVE_CITY", "FLAG_DOCUMENT_3",
    "FLOORSMAX_AVG", "FLOORSMIN_MEDI",
]


def clean_and_engineer(df):
    """Row-by-row cleaning and features, used for training and prediction."""
    df = df.replace("XNA", np.nan)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)

    df["credit_to_goods"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]
    df["annuity_to_credit"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]
    df["ext_mean"] = df[["EXT_SOURCE_1", "EXT_SOURCE_2",
                         "EXT_SOURCE_3"]].mean(axis=1)
    df["active_share"] = (df["active_credit_count"] /
                          df["bureau_credit_count"].replace(0, np.nan))

    return df.replace([np.inf, -np.inf], np.nan)


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join("artifacts", "preprocessor.pkl")


class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        """Return the WoE transformer for the final features."""
        return WoETransformer(min_iv=0)

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = clean_and_engineer(pd.read_csv(train_path))
            test_df = clean_and_engineer(pd.read_csv(test_path))
            logging.info("Read, cleaned and engineered train and test data")

            y_train = train_df[TARGET]
            y_test = test_df[TARGET]

            preprocessor = self.get_data_transformer_object()
            X_train = preprocessor.fit_transform(train_df[FINAL_FEATURES], y_train)
            X_test = preprocessor.transform(test_df[FINAL_FEATURES])

            train_arr = np.c_[X_train, y_train]
            test_arr = np.c_[X_test, y_test]

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessor,
            )
            logging.info("Saved preprocessing object")

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )
        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    from src.components.data_transformation import DataTransformation

    train_path, test_path = DataIngestion().initiate_data_ingestion()
    train_arr, test_arr, _ = DataTransformation().initiate_data_transformation(
        train_path, test_path)
    print(train_arr.shape, test_arr.shape)