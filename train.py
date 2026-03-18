import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

# Load Data
df = pd.read_csv('test_data/gold_churn_data.csv') # Ensure path matches your structure

# Creating X and y
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Step 1: Drop the 'customerID' column
X = X.drop(columns=['customerID'])

# Step 2: Convert 'TotalCharges' to numeric
X['TotalCharges'] = pd.to_numeric(X['TotalCharges'], errors='coerce')

# Step 3: Convert target column 'y' to binary values
y = y.map({'Yes': 1, 'No': 0})

# Step 4: Identify column types
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Step 5: Define preprocessing pipeline
preprocessor = ColumnTransformer(transformers=[
    ('num', SimpleImputer(strategy='mean'), numerical_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
])

# Step 6: Apply the transformation to the data
X_cleaned = preprocessor.fit_transform(X)

# Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_cleaned, y)

# Save Artifacts
with open('app/model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('app/transformer.pkl', 'wb') as f:
    pickle.dump(preprocessor, f)

print("Model and Transformer saved successfully.")