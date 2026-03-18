from flask import Flask, request, jsonify
import pandas as pd
import pickle
import os

app = Flask(__name__)

# Load model and transformer
model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
transformer_path = os.path.join(os.path.dirname(__file__), 'transformer.pkl')

with open(model_path, 'rb') as f:
    model = pickle.load(f)

with open(transformer_path, 'rb') as f:
    transformer = pickle.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        customer_data = data.get('customer')
        
        if not customer_data:
            return jsonify({"error": "Missing 'customer' key in JSON"}), 400

        # Convert to DataFrame
        df = pd.DataFrame([customer_data])
        
        # Preprocessing steps matching training
        if 'customerID' in df.columns:
            df = df.drop(columns=['customerID'])
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        
        # Transform
        X_transformed = transformer.transform(df)
        
        # Predict
        prediction = model.predict(X_transformed)[0]
        probability = model.predict_proba(X_transformed)[0][1]
        
        churn_label = "Yes" if prediction == 1 else "No"
        
        return jsonify({
            "churn_probability": round(probability, 2),
            "churn_prediction": churn_label
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)