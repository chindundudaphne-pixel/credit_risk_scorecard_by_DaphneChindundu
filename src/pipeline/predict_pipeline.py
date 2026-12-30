import os
import sys

import numpy as np
import pandas as pd

from src.components.data_transformation import FINAL_FEATURES, clean_and_engineer
from src.exception import CustomException
from src.utils import load_object

AMOUNTS = ["AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]
FLAGS = ["REGION_RATING_CLIENT_W_CITY", "REG_CITY_NOT_LIVE_CITY", "FLAG_DOCUMENT_3"]
TEXT = ["NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE",
        "OCCUPATION_TYPE", "ORGANIZATION_TYPE"]


class PredictPipeline:
    def __init__(self):
        self.preprocessor = load_object(os.path.join("artifacts", "preprocessor.pkl"))
        self.saved = load_object(os.path.join("artifacts", "model.pkl"))

    def get_options(self):
        """Dropdown values learned during training."""
        return {c: sorted(self.preprocessor.keep_[c]) + ["Other"] for c in TEXT}

    def predict(self, features):
        try:
            data = clean_and_engineer(features)[FINAL_FEATURES]
            woe = self.preprocessor.transform(data)
            model = self.saved["model"]
            X = woe.to_numpy()

            proba = model.predict_proba(X)[0, 1]
            score = (self.saved["offset"]
                     - self.saved["factor"] * model.decision_function(X)[0])

            # positive values push risk above average
            impact = pd.Series(model.coef_[0] * X[0], index=woe.columns)

            return {
                "probability": round(float(proba) * 100, 1),
                "score": int(round(score)),
                "flagged": bool(proba >= self.saved["threshold"]),
                "reasons": impact[impact > 0].nlargest(3).index.tolist(),
            }
        except Exception as e:
            raise CustomException(e, sys)


class CustomData:
    """Turn the web form into a one-row DataFrame like the training data."""

    def __init__(self, form):
        self.form = form

    def _number(self, name):
        value = self.form.get(name, "")
        return float(value) if value != "" else np.nan

    def get_data_as_data_frame(self):
        try:
            data = {name: self._number(name) for name in [
                "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", *AMOUNTS,
                "active_credit_count", "bureau_credit_count",
                "debt_to_credit_ratio", "max_days_overdue", "OWN_CAR_AGE",
                "FLOORSMAX_AVG", "FLOORSMIN_MEDI"]}

            # the training data stores time before the application as negative days
            data["DAYS_EMPLOYED"] = -self._number("years_employed") * 365.25
            data["DAYS_REGISTRATION"] = -self._number("years_registration") * 365.25
            data["DAYS_ID_PUBLISH"] = -self._number("years_id") * 365.25
            data["DAYS_LAST_PHONE_CHANGE"] = -self._number("days_phone")
            data["most_recent_credit_day"] = -self._number("days_recent_credit")

            for name in FLAGS:
                data[name] = int(self.form[name])   # must be whole numbers
            for name in TEXT:
                data[name] = self.form.get(name) or np.nan

            return pd.DataFrame([data])
        except Exception as e:
            raise CustomException(e, sys)