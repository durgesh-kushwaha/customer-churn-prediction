"""Trains the churn model and saves it.

Reads data/churn.csv, prints a short summary, saves one chart, trains a Random
Forest and saves the trained model to model/churn_model.joblib.

Run it with: python train.py
"""

import os

import joblib
import matplotlib
matplotlib.use("Agg")          # write the chart to a file, do not open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import add_new_columns

DATA_FILE = "data/churn.csv"
MODEL_FILE = "model/churn_model.joblib"
CHART_FILE = "screenshots/churn-by-contract.png"
TARGET = "Churn"               # the column we want to guess: "Yes" or "No"

# Columns that hold numbers. Every other column holds text (a category).
NUMBER_COLUMNS = ["tenure", "MonthlyCharges (Rs)", "TotalCharges (Rs)",
                  "SeniorCitizen", "bill_trend (Rs)", "addon_count"]

# The three columns features.py works out. The app shows these numbers, so the
# model gets to see them too.
NEW_COLUMNS = ["bill_trend (Rs)", "addon_count", "autopay"]

RANDOM_STATE = 42              # fixed, so the split is the same on every run


def load_data():
    df = pd.read_csv(DATA_FILE)

    # TotalCharges is text in this file and a few rows are blank. to_numeric
    # turns it into numbers and the blanks become 0, which is what a customer
    # who has not paid anything yet looks like.
    df["TotalCharges (Rs)"] = pd.to_numeric(df["TotalCharges (Rs)"], errors="coerce")
    df["TotalCharges (Rs)"] = df["TotalCharges (Rs)"].fillna(0)
    return df


def show_summary(df):
    print("Rows and columns:", df.shape)
    print()
    print("First 5 rows:")
    print(df.head())
    print()
    print("Average monthly bill: Rs {:,.0f}".format(df["MonthlyCharges (Rs)"].mean()))
    print("Average total paid so far: Rs {:,.0f}".format(df["TotalCharges (Rs)"].mean()))
    print("Average months with the company:", round(df["tenure"].mean(), 1))
    print()
    left = (df[TARGET] == "Yes").sum()
    print("Customers who left:", left, "out of", len(df),
          "({:.2f} %)".format(left / len(df) * 100))

    # Payment method is one of the six things a company looks at, so print how
    # many customers pay on their own instead of automatically.
    automatic = df["PaymentMethod"].str.contains("automatic").sum()
    print("Customers on automatic payment:", automatic, "out of", len(df),
          "({:.2f} %)".format(automatic / len(df) * 100))


def save_chart(df):
    os.makedirs("screenshots", exist_ok=True)

    # For every contract type, what share of its customers left.
    counts = df.groupby(["Contract", TARGET]).size().unstack()
    share = counts["Yes"] / counts.sum(axis=1) * 100

    fig, ax = plt.subplots(figsize=(7, 4))
    share.plot(kind="bar", ax=ax, color="#c2410c")
    ax.set_title("Customers who left, by contract type")
    ax.set_ylabel("Percent who left")
    ax.set_xlabel("")
    ax.set_ylim(0, 100)
    plt.xticks(rotation=0)
    for position, value in enumerate(share):
        ax.text(position, value + 2, "{:.1f}%".format(value), ha="center")
    plt.tight_layout()
    plt.savefig(CHART_FILE)
    plt.close()

    print()
    print("Saved the chart to", CHART_FILE)
    print(share.round(1).to_string())


def build_model(columns):
    # StandardScaler puts the number columns on a similar scale. OneHotEncoder
    # turns each text column into one 0/1 column per category.
    numbers = [name for name in NUMBER_COLUMNS if name in columns]
    texts = [name for name in columns if name not in numbers]

    prepare = ColumnTransformer([
        ("numbers", StandardScaler(), numbers),
        ("text", OneHotEncoder(handle_unknown="ignore"), texts),
    ])

    # A Pipeline holds the preparation and the forest together, so the app
    # prepares a new customer exactly the way the training rows were prepared.
    model = Pipeline([
        ("prepare", prepare),
        ("forest", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
    ])
    return model


def score_model(X, y):
    """Train on 80% of the rows, then score the 20% kept aside."""
    # Keep 20% of the customers aside, to test on rows the model never saw.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)

    model = build_model(list(X.columns))
    model.fit(X_train, y_train)

    # score() is the share of the test rows the model got right.
    accuracy = model.score(X_test, y_test)

    # The chance it gave each test customer, against what really happened.
    # A 0.30 chance for a customer who stayed is an error of 0.30.
    chance = model.predict_proba(X_test)[:, 1]
    happened = (y_test == "Yes").astype(int)
    mae = np.mean(np.abs(chance - happened))

    return model, accuracy, mae, len(X_train), len(X_test), X_test, y_test


def show_who_it_misses(model, X_test, y_test):
    """How many of the customers who really left did it catch?"""
    answer = model.predict(X_test)
    chance = model.predict_proba(X_test)[:, 1]
    really_left = (y_test == "Yes").values

    caught = int((answer[really_left] == "Yes").sum())
    missed = int(really_left.sum()) - caught

    # Precision: when it says a customer leaves, how often is it right?
    # Recall: of the customers who really left, how many did it catch?
    precision = precision_score(y_test, answer, pos_label="Yes")
    recall = recall_score(y_test, answer, pos_label="Yes")
    auc = roc_auc_score(really_left.astype(int), chance)

    print()
    print("Of the {} test customers who really left, it caught {} and missed {}."
          .format(int(really_left.sum()), caught, missed))
    print("Precision on leavers: {:.1f} %   Recall: {:.1f} %   ROC-AUC: {:.3f}"
          .format(precision * 100, recall * 100, auc))
    print("So when it names a customer as leaving it is right about {:.0f} times in 100,"
          .format(precision * 100))
    print("and it finds {:.0f} of every 100 customers who really go."
          .format(recall * 100))


def main():
    df = load_data()
    show_summary(df)
    save_chart(df)

    # Add the three columns we work out ourselves.
    df = add_new_columns(df)
    y = df[TARGET]

    # First run without them, so the two runs can be compared.
    old_columns = [name for name in df.columns if name not in NEW_COLUMNS + [TARGET]]
    _, old_accuracy, old_mae, train_rows, test_rows, _, _ = score_model(df[old_columns], y)

    # Then with them. This is the model the app uses.
    new_columns = [name for name in df.columns if name != TARGET]
    model, accuracy, mae, _, _, X_test, y_test = score_model(df[new_columns], y)

    print()
    print("Training rows:", train_rows, " test rows:", test_rows)
    print("Without the 3 new columns: {:.2f} % accuracy, {:.3f} average error in the chance"
          .format(old_accuracy * 100, old_mae))
    print("With the 3 new columns:    {:.2f} % accuracy, {:.3f} average error in the chance"
          .format(accuracy * 100, mae))
    print("That means it gets about", round(accuracy * 100),
          "customers right out of every 100 it has never seen.")

    # Accuracy says how many answers are right. This says which ones are wrong.
    show_who_it_misses(model, X_test, y_test)

    os.makedirs("model", exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    print()
    print("Saved the model to", MODEL_FILE)


if __name__ == "__main__":
    main()
