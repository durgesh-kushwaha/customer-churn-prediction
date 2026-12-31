"""Asks the saved model about three example customers, in the terminal.

It is the same model the Streamlit app uses, only without the buttons.

Run it with: python predict.py    (run python train.py first)
"""

import os

import joblib
import pandas as pd

from features import add_new_columns, addons_that_apply

MODEL_FILE = "model/churn_model.joblib"

# One ordinary customer. Each example below changes only the few details that
# tell its story; everything else stays as it is here.
ORDINARY_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges (Rs)": 2794.86,
    "TotalCharges (Rs)": 33538.32,
}

# The model was trained with the three columns features.py works out.
MODEL_COLUMNS = list(ORDINARY_CUSTOMER.keys()) + ["bill_trend (Rs)", "addon_count", "autopay"]

EXAMPLES = [
    ("Ramesh: one month in, fibre optic, pays by electronic check", {
        "tenure": 1,
        "InternetService": "Fiber optic",
        "MonthlyCharges (Rs)": 8239.44,
        "TotalCharges (Rs)": 8239.44,
    }),
    ("Sunita: two years in, still on a monthly plan, pays by electronic check", {
        "tenure": 24,
        "MonthlyCharges (Rs)": 8125.11,
        "TotalCharges (Rs)": 195002.64,
    }),
    ("Arjun: nearly five years in, two year contract, has tech support", {
        "tenure": 58,
        "Contract": "Two year",
        "TechSupport": "Yes",
        "OnlineSecurity": "Yes",
        "MonthlyCharges (Rs)": 9353.19,
        "TotalCharges (Rs)": 542453.40,
    }),
]


def main():
    if not os.path.exists(MODEL_FILE):
        print("Model file not found. Run python train.py first.")
        return

    model = joblib.load(MODEL_FILE)

    for title, changes in EXAMPLES:
        customer = dict(ORDINARY_CUSTOMER)
        customer.update(changes)

        # The model wants a table, so one customer becomes a one-row table.
        rows = add_new_columns(pd.DataFrame([customer]))
        answer = model.predict(rows[MODEL_COLUMNS])[0]          # "Yes" or "No"
        chance = model.predict_proba(rows[MODEL_COLUMNS])[0][1]  # the "Yes" chance
        row = rows.iloc[0]

        print(title)
        print("  months with the company:", customer["tenure"])
        print("  monthly bill: Rs {:,.0f}".format(customer["MonthlyCharges (Rs)"]))
        print("  add-ons held: {} of {}".format(row["addon_count"], addons_that_apply(row)))
        if answer == "Yes":
            print("  -> likely to leave. Chance of leaving: {:.1f} %".format(chance * 100))
        else:
            print("  -> likely to stay. Chance of leaving: {:.1f} %".format(chance * 100))
        print()


if __name__ == "__main__":
    main()
