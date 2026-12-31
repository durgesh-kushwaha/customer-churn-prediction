"""The three extra columns, worked out from columns that are already real.

train.py adds them before training, and app.py adds them before asking the
model, so both always build the same numbers the same way.
"""

# The add-ons a customer can hold. Each one is a real column in the data.
ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "MultipleLines",
]


def add_new_columns(df):
    """Return the rows with bill_trend (Rs), addon_count and autopay added."""
    df = df.copy()

    # What the customer pays now, minus what they have paid on average so far.
    # A positive number means the bill has gone up.
    months = df["tenure"].clip(lower=1)
    average_bill = df["TotalCharges (Rs)"] / months
    trend = df["MonthlyCharges (Rs)"] - average_bill

    # Someone who has not finished a month yet has no history, so no trend.
    df["bill_trend (Rs)"] = trend.where(df["tenure"] > 0, 0.0)

    # How many add-ons the customer holds.
    holds = df[ADDON_COLUMNS] == "Yes"
    df["addon_count"] = holds.sum(axis=1)

    # Automatic payment is a yes or no, read out of the payment method.
    automatic = df["PaymentMethod"].str.contains("automatic")
    df["autopay"] = automatic.map({True: "Yes", False: "No"})

    return df


def addons_that_apply(row):
    """How many add-ons this customer could hold: one for phone, six for internet."""
    total = 0
    if row["PhoneService"] == "Yes":
        total = total + 1
    if row["InternetService"] != "No":
        total = total + 6
    return total
