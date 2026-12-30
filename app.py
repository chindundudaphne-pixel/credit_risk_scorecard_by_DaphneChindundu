from flask import Flask, request, render_template

from src.pipeline.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__)
app = application

pipeline = PredictPipeline()

# (name, label, required)
NUMBERS = [
    ("AMT_CREDIT", "Loan amount", True),
    ("AMT_ANNUITY", "Loan annuity", True),
    ("AMT_GOODS_PRICE", "Price of goods", True),
    ("EXT_SOURCE_1", "External score 1 (0 to 1)", False),
    ("EXT_SOURCE_2", "External score 2 (0 to 1)", False),
    ("EXT_SOURCE_3", "External score 3 (0 to 1)", False),
    ("years_employed", "Years in current job", False),
    ("years_registration", "Years since registration changed", False),
    ("years_id", "Years since ID document changed", False),
    ("days_phone", "Days since phone changed", False),
    ("OWN_CAR_AGE", "Car age in years", False),
    ("bureau_credit_count", "Number of bureau credits", True),
    ("active_credit_count", "Number of active credits", True),
    ("debt_to_credit_ratio", "Debt to credit ratio", False),
    ("max_days_overdue", "Maximum days overdue", False),
    ("days_recent_credit", "Days since latest credit application", False),
    ("FLOORSMAX_AVG", "Building max floors (0 to 1)", False),
    ("FLOORSMIN_MEDI", "Building min floors (0 to 1)", False),
]

CHOICES = [
    ("REGION_RATING_CLIENT_W_CITY", "Region rating", [1, 2, 3]),
    ("REG_CITY_NOT_LIVE_CITY", "Registered and living city differ (1 = yes)", [0, 1]),
    ("FLAG_DOCUMENT_3", "Document 3 provided (1 = yes)", [0, 1]),
]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    result = None
    if request.method == "POST":
        data = CustomData(request.form).get_data_as_data_frame()
        result = pipeline.predict(data)

    return render_template("home.html", numbers=NUMBERS, choices=CHOICES,
                           options=pipeline.get_options(),
                           values=request.form, result=result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)