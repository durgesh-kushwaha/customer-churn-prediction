"""A Streamlit page that asks the saved model about a customer.

The form is grouped under the six things a telecom checks before a customer
leaves. Press Predict and the answer appears under the button, followed by one
short line for each of the six. Below that there is a second way in: upload a
CSV of many customers at once.

Run it with: streamlit run app.py    (run python train.py first)
"""

import joblib
import pandas as pd
import streamlit as st

from features import add_new_columns, addons_that_apply

MODEL_FILE = "model/churn_model.joblib"

# The 19 columns the data really has, with a normal value for each. The form
# changes the ones a customer differs in.
CUSTOMER = {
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

CUSTOMER_COLUMNS = list(CUSTOMER.keys())

# features.py works these three out from the columns above. The model was
# trained with them, so every row has to carry them before we ask.
NEW_COLUMNS = ["bill_trend (Rs)", "addon_count", "autopay"]
MODEL_COLUMNS = CUSTOMER_COLUMNS + NEW_COLUMNS

# These four must hold numbers. The CSV check below looks at them.
NUMBER_COLUMNS = ["tenure", "SeniorCitizen", "MonthlyCharges (Rs)", "TotalCharges (Rs)"]

PAYMENT_METHODS = ["Electronic check", "Mailed check",
                   "Bank transfer (automatic)", "Credit card (automatic)"]

ADDON_CHOICES = ["No", "Yes", "No internet service"]


def columns_holding_text(batch, names):
    """Name the number columns that hold words in this file."""
    bad = []
    for name in names:
        numbers = pd.to_numeric(batch[name], errors="coerce")
        is_text = numbers.isna() & batch[name].notna()
        if is_text.any():
            bad.append(name)
    return bad


def bill_line(row):
    """Where the bill is going, in one short line."""
    if row["tenure"] == 0:
        return "Bill: new customer, Rs {:,.0f} now, no history yet.".format(
            row["MonthlyCharges (Rs)"])

    # What they pay now against what they have paid on average so far.
    average = row["TotalCharges (Rs)"] / row["tenure"]
    trend = row["bill_trend (Rs)"]

    # A hundred rupees is small on a bill this size, so it counts as steady.
    if trend > 100:
        where = "rising"
    elif trend < -100:
        where = "falling"
    else:
        where = "steady"
    return "Bill: {}, Rs {:,.0f} now against Rs {:,.0f} average so far.".format(
        where, row["MonthlyCharges (Rs)"], average)


def payment_line(row):
    if row["autopay"] == "Yes":
        return "Payment: automatic, {}.".format(row["PaymentMethod"].lower())
    return "Payment: manual, {}.".format(row["PaymentMethod"].lower())


def contract_line(row):
    if row["tenure"] == 0:
        return "Contract: {}, not a month in yet.".format(row["Contract"].lower())
    return "Contract: {}, {} months in.".format(row["Contract"].lower(), row["tenure"])


def services_line(row):
    held = row["addon_count"]
    total = addons_that_apply(row)
    support = "yes" if row["TechSupport"] == "Yes" else "no"
    return "Services: {} of {} add-ons held, tech support {}.".format(held, total, support)


def profile_line(row):
    parts = ["senior citizen" if row["SeniorCitizen"] == 1 else "not a senior"]
    parts.append("has a partner" if row["Partner"] == "Yes" else "no partner")
    parts.append("has dependents" if row["Dependents"] == "Yes" else "no dependents")
    parts.append(row["gender"].lower())
    return "Profile: " + ", ".join(parts) + "."


st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉")

st.title("Will this customer leave?")
st.write("Fill in the customer's details. The model was trained on 7,043 telecom "
         "customers and gets about 79 out of 100 right. All amounts are in rupees.")

# If train.py has not been run yet there is no model file. Say that in one
# plain line instead of showing a long error.
try:
    model = joblib.load(MODEL_FILE)
except FileNotFoundError:
    st.error("Model file not found. Run python train.py first, then reload this page.")
    st.stop()

# ---------------------------------------------------------------------------
# The form, grouped under the six signals.
# ---------------------------------------------------------------------------
st.subheader("1. Money")
st.write("The bill, how it is paid, and whether the bill is going up.")

left, right = st.columns(2)
with left:
    monthly = st.number_input("Monthly bill (Rs)", min_value=0.0, max_value=20000.0,
                              value=2794.86, step=100.0)
    payment = st.selectbox("Payment method", PAYMENT_METHODS)
with right:
    total = st.number_input("Total paid so far (Rs)", min_value=0.0,
                            max_value=1500000.0, value=33538.32, step=1000.0)
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])

st.subheader("2. Contract and tenure")
st.write("The contract type, and how long the customer has stayed.")

left, right = st.columns(2)
with left:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
with right:
    tenure = st.slider("Months with the company", 0, 72, 12)

st.subheader("3. Usage")
st.write("Data, calls, roaming: this dataset does not have them, so there is nothing to fill in.")

st.subheader("4. Complaints and service")
st.write("Which services the customer holds. How many complaints they filed is not in this dataset.")

left, right = st.columns(2)
with left:
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    security = st.selectbox("Online security", ADDON_CHOICES)
    backup = st.selectbox("Online backup", ADDON_CHOICES)
    device = st.selectbox("Device protection", ADDON_CHOICES)
    streaming_tv = st.selectbox("Streaming TV", ADDON_CHOICES)
with right:
    phone = st.selectbox("Phone service", ["Yes", "No"])
    lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    support = st.selectbox("Tech support", ADDON_CHOICES)
    streaming_movies = st.selectbox("Streaming movies", ADDON_CHOICES)

st.subheader("5. MNP request")
st.write("A request to move the number to another company is not in this dataset.")

st.subheader("6. Profile")
st.write("Who the customer is.")

left, right = st.columns(2)
with left:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.checkbox("Senior citizen")
with right:
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])

if st.button("Predict", type="primary"):
    customer = dict(CUSTOMER)
    customer.update({
        "gender": gender,
        "SeniorCitizen": 1 if senior else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": lines,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges (Rs)": monthly,
        "TotalCharges (Rs)": total,
    })

    rows = add_new_columns(pd.DataFrame([customer]))
    answer = model.predict(rows[MODEL_COLUMNS])[0]
    chance = model.predict_proba(rows[MODEL_COLUMNS])[0][1]

    st.divider()
    if answer == "Yes":
        st.error("This customer is likely to leave. "
                 "Chance of leaving: {:.1f} %".format(chance * 100))
    else:
        st.success("This customer is likely to stay. "
                   "Chance of leaving: {:.1f} %".format(chance * 100))

    st.write("Contract type moves this most: month-to-month customers leave "
             "43 in 100, one year 11, two year 3.")

    # One short line for each of the six signals. Where the dataset has the
    # value we show it; where it does not, we say so.
    row = rows.iloc[0]
    st.subheader("What these six signals say")
    st.write(bill_line(row))
    st.write(payment_line(row))
    st.write(contract_line(row))
    st.write(services_line(row))
    st.write(profile_line(row))
    st.write("Usage: not in this dataset, so no data, calls or roaming.")
    st.write("MNP request: not in this dataset.")

# ---------------------------------------------------------------------------
# The second way in: a whole list of customers in one file.
# ---------------------------------------------------------------------------
st.divider()
st.header("Many at once - upload a CSV")
st.write("Upload a CSV with one customer per row. You get the same columns "
         "back with the answer added.")

uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded is not None:
    try:
        batch = pd.read_csv(uploaded)
    except Exception:
        st.warning("This file could not be read as a CSV file.")
    else:
        missing = [name for name in CUSTOMER_COLUMNS if name not in batch.columns]
        if missing:
            st.warning("This file is missing these columns: " + ", ".join(missing))
        else:
            bad = columns_holding_text(batch, NUMBER_COLUMNS)
            if bad:
                st.warning("This file has words where a number should be, in: "
                           + ", ".join(bad))
            else:
                rows = add_new_columns(batch[CUSTOMER_COLUMNS])
                answers = model.predict(rows[MODEL_COLUMNS])
                chances = model.predict_proba(rows[MODEL_COLUMNS])[:, 1]

                scored = batch.copy()
                scored["will_leave"] = answers
                scored["chance_of_leaving_%"] = [round(float(c) * 100, 1) for c in chances]

                leaving = int((answers == "Yes").sum())
                st.write(str(len(scored)) + " customers, "
                         + str(leaving) + " likely to leave.")

                # Show the few columns that tell the story, answers last. The
                # download below keeps every column of the file you uploaded.
                show = scored[["tenure", "Contract", "MonthlyCharges (Rs)",
                               "will_leave", "chance_of_leaving_%"]]
                st.dataframe(show, hide_index=True)

                st.download_button(
                    "Download the scored CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="scored_" + uploaded.name,
                    mime="text/csv",
                )
