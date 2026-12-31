# Customer Churn Prediction

A telecom company loses customers. Every month some of them stop paying and
move to another company. That is called churn.

This project looks at one customer at a time. You fill in the details a telecom
really keeps about them, and it answers one question: is this customer likely
to leave? It answers with a yes or a no, and with a percentage, so you can see
how sure it is.

The form is grouped under the six things a company checks before a customer
leaves, and under the answer there is one short line for each of the six.

![](screenshots/app-answer.png)

The model is a Random Forest, built with pandas, scikit-learn and matplotlib,
and the page you fill in is Streamlit. Every technique in the code is from the
CodeWithHarry Data Science course, except Streamlit.

## The six signals, and what this data has

| Signal | In this data | What the app shows |
| --- | --- | --- |
| 1. Money | Yes, partly | Monthly bill, payment method (automatic or manual), paperless billing, and whether the bill is going up |
| 2. Contract and tenure | Yes | Month-to-month, one year or two year, and how many months the customer has stayed |
| 3. Usage | No | One line saying the data has no data, calls or roaming |
| 4. Complaints and service | Yes, partly | The services the customer holds, and how many add-ons |
| 5. MNP request | No | One line saying the data has no porting request |
| 6. Profile | Yes | Senior citizen, partner, dependents, gender |

The three that are not in the data are not in the data at all. A real telecom
records whether the bill was paid late, how much data and how many calls the
customer used each month, how many complaints they raised, the network quality
in their area, the contract end date, and whether they asked to move their
number to another company. None of that is in this file, so this project does
not guess at it and does not make up a column for it.

## The numbers this project really got

| What | Result |
| --- | --- |
| Customers in the data | 7,043 rows, 20 columns |
| Customers who left | 1,869 (26.54%) |
| Rows used for training / for testing | 5,634 / 1,409 |
| Accuracy on the test rows | **79.21%** |
| Average error in the chance (MAE) | 0.272 |
| Accuracy without the three new columns | 79.13% |
| MAE without the three new columns | 0.270 |
| Always guessing "stays" would score | 73.46% |
| Left on a month-to-month contract | 42.7% |
| Left on a one year contract | 11.3% |
| Left on a two year contract | 2.8% |
| Average monthly bill | Rs 6,064 |
| Average months with the company | 32.4 |
| Customers paying automatically | 3,066 (43.53%) |
| Customers who really left, in the test rows | 373 |
| Of those, caught by the model | 175 (46.9%) |
| Of the customers it named as leaving, really left | 64.8% |
| ROC-AUC (how well it ranks customers) | 0.840 |

## What is in this folder

```
customer-churn-prediction/
├── data/
│   └── churn.csv                the data, one row per customer
├── screenshots/
│   ├── training-output.png      what train.py printed
│   ├── prediction-demo.png      what predict.py printed
│   ├── app-form-1.png           sections 1 and 2 of the form, filled
│   ├── app-form-2.png           sections 3, 4 and 5 of the form
│   ├── app-answer.png           section 6, the answer, and the six signals
│   ├── csv-upload.png           the CSV upload after a run
│   └── churn-by-contract.png    the chart train.py draws
├── app.py                       the Streamlit page
├── features.py                  the three columns worked out from real ones
├── predict.py                   three example customers in the terminal
├── train.py                     reads the data, trains, saves the model
├── requirements.txt             the packages to install
├── sample_input.csv             five customers to try the CSV upload with
├── .gitignore                   keeps the model file out of git
├── model/                       created by train.py, not in git
└── README.md
```

## How to run it

This needs Python 3.12 or newer. Check yours with `python --version`.

Open a terminal inside this folder, then run these four commands in order.

1. Install the packages. It takes a minute or two.

   ```
   pip install -r requirements.txt
   ```

2. Train the model and save the chart. It takes a few seconds.

   ```
   python train.py
   ```

   The last lines say how many rows were used for training and testing, the
   accuracy and the average error, both with and without the three new columns,
   how many of the customers who really left it caught, and where the model was
   saved.

3. Start the app.

   ```
   streamlit run app.py
   ```

   The app opens in your browser at http://localhost:8501. Keep the terminal
   window open while you use it. Press Ctrl+C there to stop it.

4. Optional: see the model work without a browser.

   ```
   python predict.py
   ```

   It prints three example customers. Ramesh has been with the company one
   month and the model gives him a 78.0% chance of leaving. Sunita has been
   there two years and gets 29.0%. Arjun is on a two year contract and gets
   11.0%.

## What each file does

- `train.py` reads the CSV, prints a short summary, saves one chart, trains the
  Random Forest twice (with and without the three new columns) and saves the
  second one to `model/churn_model.joblib`.
- `features.py` works out the three new columns from the real ones. Both
  `train.py` and `app.py` use it, so the numbers are built the same way in both.
- `app.py` is the page you use. It has the six sections of the form, the answer,
  the six signal lines, and the CSV upload for a whole list of customers.
- `predict.py` asks the same saved model about three made up customers and
  prints the answers in the terminal.
- `sample_input.csv` is a five row file to try the upload with.

## How it works, in plain words

1. **Read the table.** `pd.read_csv` loads `data/churn.csv` into a DataFrame.
   `TotalCharges (Rs)` comes in as text with a few blanks, so `pd.to_numeric`
   makes it numbers and the blanks become 0.
2. **Add three columns.** `features.py` works out the bill trend, the number of
   add-ons, and whether payment is automatic. All three come from columns that
   are already in the file. Details are in the next section.
3. **Split the columns.** Six columns hold numbers: `tenure`,
   `MonthlyCharges (Rs)`, `TotalCharges (Rs)`, `SeniorCitizen`,
   `bill_trend (Rs)` and `addon_count`. The rest hold text, like `Contract`,
   `autopay` or `InternetService`.
4. **Prepare the columns.** `StandardScaler` puts the number columns on a
   similar scale. `OneHotEncoder` turns each text column into 0/1 columns, one
   per category. `ColumnTransformer` sends each group of columns to the right
   one.
5. **Keep some rows aside.** `train_test_split` holds back 20% of the customers.
   The model learns from the other 80% and is scored on the 20% it has never
   seen. That is the only honest way to measure it.
6. **Train.** `RandomForestClassifier` builds 200 small decision trees, each on
   a random part of the data, and the trees vote. A forest is harder to fool
   than a single tree.
7. **Save.** `joblib.dump` writes the preparation steps and the forest into one
   file, so the app does not have to repeat any of it.
8. **Use it.** The app collects the details, builds a one row table, adds the
   same three columns, and calls `predict` for the yes or no and `predict_proba`
   for the percentage.

## The three new columns

These are worked out from columns that are already in the file, so they are
real numbers, not made up ones.

- **bill_trend (Rs)**: the bill now, minus the average bill so far. The average
  is `TotalCharges (Rs)` divided by `tenure`. A customer paying Rs 6,200 now
  who has paid Rs 4,500 a month on average is Rs 1,700 up. A customer who has
  not finished a month yet has no history, so the trend is 0.
- **addon_count**: how many of the add-ons the customer holds. The add-ons are
  online security, online backup, device protection, tech support, streaming TV,
  streaming movies and multiple lines. The app shows it as "2 of 7", where the
  7 is the number that apply: six for internet, one for phone.
- **autopay**: yes when the payment method says automatic (bank transfer or
  credit card), no for electronic check or mailed check.

These three are also shown to the model, not only to you. Adding them changed
the accuracy from 79.13% to 79.21% and the average error in the chance from
0.270 to 0.272. Both moves are smaller than the difference you get by changing
the random split, so the honest reading is that they neither help nor hurt. They
stay because they come from real columns and the app shows those three numbers
anyway.

## What accuracy and MAE mean

**Accuracy** is the share of the 1,409 test rows the model sorted correctly.
79.21% means about 79 customers out of every 100 it has never seen. About 21 out
of 100 are sorted wrongly.

**MAE** is the mean absolute error, and here it is measured on the chance, not
on the answer. If the model says a customer has a 0.30 chance of leaving and
they stay, that row is off by 0.30. Add up those misses over the 1,409 rows and
divide by 1,409: that is the MAE. 0.272 means the chance it prints is on average
about 27 points away from what really happened. Most customers stay, so a model
that is right about the answer can still be far off on the chance.

## The naive baseline

A model that always answers "stays" would be right 73.46% of the time, because
73.46% of the customers in this file stayed. This model scores 79.21%, so it is
about 5.75 points better than that. The gain is small, and it comes from one
signal above all: contract type. 42.7% of month-to-month customers left, against
2.8% of two year customers.

On the chance, a model that said 26.54% to every single customer would score
0.390 on the same MAE. This model scores 0.272, so it is better than that too.

## Who it misses

Accuracy says how many answers are right. It does not say which ones are wrong,
and on a file where 73 in 100 customers stay, that matters.

Of the 373 customers in the test rows who really left, the model caught 175 and
missed 198. When it names a customer as leaving, it is right about 65 times in
100. So it finds about 47 of every 100 customers who actually go.

A retention team that wants to catch more can use the percentage instead of the
yes or no. The app prints a chance for every customer, so a lower cut-off, say
30%, catches more leavers and raises more false alarms. ROC-AUC, which measures
how well it ranks customers rather than where it cuts, is 0.840.

## The CSV upload

Below the form there is a second way in. Upload a CSV with one customer per row
and the same model scores every row. You get a line saying how many customers
there are and how many are likely to leave, a small table with the answers, and
a button that downloads the file with `will_leave` and `chance_of_leaving_%`
added to every row.

The file needs the same 19 columns the data has. The app adds the three new
columns itself. `sample_input.csv` has all 19. If a column is missing, or a
number column holds words, the app names that column and stops, instead of
crashing.

## The data

`data/churn.csv` is the IBM Telco Customer Churn sample dataset, which IBM
published for its own churn tutorial:
https://github.com/IBM/telco-customer-churn-on-icp4d

The 20 columns are gender, SeniorCitizen, Partner, Dependents, tenure,
PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup,
DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract,
PaperlessBilling, PaymentMethod, MonthlyCharges (Rs), TotalCharges (Rs) and
Churn. One row is one customer. Churn is the answer: Yes if they left, No if
they stayed.

The original file records money in US dollars. Because this project is Indian,
every amount was converted to rupees at Rs 93.63 = $1, and the two money
columns are now called `MonthlyCharges (Rs)` and `TotalCharges (Rs)`. Nothing
else was changed: no rows were added or removed. The only other edit is that the
few blank `TotalCharges` cells became 0, which is what a customer who has not
paid anything yet has paid.

## What it does not do

- It cannot see late payments, usage, complaints or an MNP request, because this
  file does not have them. If you need those, you need a different dataset.
- It does not say why a customer leaves. It only says how likely that is.
- 79% is not a promise. One customer in five is sorted wrongly.
- It leans on contract type and tenure more than on anything else. On 400 real
  customers, changing the contract from month-to-month to two year moved the
  chance by about 14 points on average, adding two years to the tenure by about
  14, and raising the monthly bill by Rs 2,000 by about 8. So in practice it is
  close to a "month-to-month customers leave" model, and the rest of the fields
  add less than those three.
- It is a learning project. Do not use it to make real business decisions
  without testing it on fresh data first.
