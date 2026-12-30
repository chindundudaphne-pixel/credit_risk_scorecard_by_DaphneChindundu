import os
import sys
import mlflow
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Split training and test input data")
            X_train, y_train = train_array[:, :-1], train_array[:, -1].astype(int)
            X_test, y_test = test_array[:, :-1], test_array[:, -1].astype(int)

            model = LogisticRegression(max_iter=1000)

            # choose the threshold from training data only (best F1)
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            oof = cross_val_predict(model, X_train, y_train, cv=cv,
                                    method="predict_proba")[:, 1]
            p, r, t = precision_recall_curve(y_train, oof)
            f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
            threshold = float(t[f1.argmax()])

            model.fit(X_train, y_train)

            proba = model.predict_proba(X_test)[:, 1]
            pred = (proba >= threshold).astype(int)
            metrics = {
                "roc_auc": roc_auc_score(y_test, proba),
                "pr_auc": average_precision_score(y_test, proba),
                "precision": precision_score(y_test, pred),
                "recall": recall_score(y_test, pred),
                "threshold": threshold,
            }
            logging.info(f"Test metrics: {metrics}")

            if metrics["roc_auc"] < 0.70:
                raise ValueError("Model ROC AUC is below 0.70")
            if (model.coef_ > 0).any():
                logging.warning("Some WoE coefficients are positive")

            factor = 20 / np.log(2)
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj={"model": model, "threshold": threshold,
                     "factor": factor,
                     "offset": 600 - factor * np.log(20)},
            )

            mlflow.set_tracking_uri("sqlite:///mlflow.db")
            mlflow.set_experiment("credit_risk_scorecard")

            with mlflow.start_run(run_name="woe_logistic_regression"):
                mlflow.log_params({
                    "model": "LogisticRegression",
                    "C": model.C,
                    "max_iter": model.max_iter,
                    "n_features": X_train.shape[1],
                })
                mlflow.log_metrics(metrics)
                mlflow.log_artifact(self.model_trainer_config.trained_model_file_path)
                mlflow.log_artifact(os.path.join("artifacts", "preprocessor.pkl"))
            return metrics

        except Exception as e:
            raise CustomException(e, sys)


