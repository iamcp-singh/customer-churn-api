# Customer Churn Prediction API

So basically, I built an API that predicts whether customers are gonna leave a company or not. It's a Flask app that takes customer data and tells you the churn probability.

## What This Does

- Takes customer info and predicts if they'll churn (leave the company)
- Can process customers one at a time through the API
- Can also batch process like 100 customers at once
- Logs everything so I can see what's happening
- Has model files saved so I don't have to retrain every time

## How It's Organized

```
customer-churn-api/
├── app/
│   ├── __init__.py               # just an empty file, makes Python treat app as a module
│   ├── main.py                   # the Flask app itself
│   ├── model.pkl                 # the trained ML model (RandomForest)
│   ├── transformer.pkl           # preprocessing stuff (scaling, encoding, etc)
│   └── utils.py                  # helper functions (empty for now)
├── test_data/
│   ├── sample_input.json         # example of what to send to the API
│   ├── all_customers.csv         # test data with 100 customers
│   └── gold_churn_data.csv       # training data (7000+ customers)
├── logs/
│   └── batch_log.txt             # logs from running batch.py
├── batch.py                      # the script that scores lots of customers
├── train.py                      # trains the model (run this to retrain)
├── requirements.txt              # what packages you need to install
├── README.md                     # this file lol
└── .gitignore                    # tells git to ignore some files
```

## Getting Started

First, create a virtual environment (this is good practice):
```bash
python -m venv .venv
```

Then activate it:
```bash
# On Windows:
.venv\Scripts\activate

Install the dependencies:
```bash
pip install -r requirements.txt
```

This just installs Flask, pandas, scikit-learn, numpy, and requests.

## Running the API

To start the server:
```bash
python -m app.main
```

It'll start on `http://localhost:8000`

## Using the API

There's one endpoint: `/predict` and you POST to it.

You send customer data like this:
```json
{
  "customer": {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
    "tenure_years": 1.0,
    "spend_per_month": 29.85
  }
}
```

And you get back:
```json
{
  "churn_prediction": "No",
  "churn_probability": 0.28
}
```

So it tells you if they'll churn (Yes/No) and how confident it is (0.28 = 28%).

## Batch Processing

If you have a bunch of customers to score at once:
```bash
python batch.py --input test_data/all_customers.csv
```

This reads the CSV, sends each customer to the API, and saves results to `scored_customers.csv`.

Also creates a log file in `logs/batch_log.txt` with:
- How many customer records it processed
- How many failed
- Average churn probability across all customers

## Retraining

If you want to train a new model:
```bash
python train.py
```

It loads the training data, preprocesses everything, trains a RandomForest, and saves the files.

## Maintenance & Monitoring

Honestly, I learned a lot about what can go wrong in production, so here's my plan to keep this thing working:

### When Should I Retrain?

- Every 3 months or so (or whenever we get a bunch of new labeled data)
- If accuracy starts dropping and customers are complaining
- If the business changes (like pricing, new features, etc)

Just run `train.py` again with new data and it'll retrain the model. I'll compare it to the old one first to make sure it's actually better before deploying.

### How to Spot Problems (Drift Detection)

**Input Side:**
I'm gonna check if customer behavior is changing. Like if everyone suddenly has way different tenure or monthly charges than before, that's weird. I'll track the average and spread of key features and if something's off, I'll know.

**Output Side:**
I'll check the predicted churn probabilities every day. If the average suddenly goes from 0.4 to 0.8, something's wrong - either the database changed or my model broke. 

### Keeping Multiple Versions

Instead of replacing the model, I'll keep a few versions:
- `model_v1.0.pkl` and `transformer_v1.0.pkl`
- `model_v1.1.pkl` and `transformer_v1.1.pkl`
- etc.

So if the new model is bad, I can quickly swap back to the old one while I figure out what happened.

## What You Need to Install

Just check requirements.txt:
- Flask (the web framework)
- pandas (for data manipulation)
- scikit-learn (the ML stuff)
- requests (for the batch script to call the API)
- numpy (number crunching)