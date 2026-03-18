import pandas as pd
import requests
import json
import logging
import os
import argparse

# Setup Logging
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    filename='logs/batch_log.txt',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True, help='Path to input CSV')
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    results = []
    total_requests = 0
    failed_requests = 0
    probabilities = []

    logging.info(f"Starting batch job with {len(df)} records.")

    for index, row in df.iterrows():
        total_requests += 1
        try:
            # Prepare JSON payload
            customer_dict = row.to_dict()
            payload = {"customer": customer_dict}
            
            # Send request
            response = requests.post('http://localhost:8000/predict', json=payload)
            
            if response.status_code == 200:
                data = response.json()
                results.append({
                    'customerID': customer_dict.get('customerID'),
                    'churn_prediction': data['churn_prediction'],
                    'churn_probability': data['churn_probability']
                })
                probabilities.append(data['churn_probability'])
            else:
                failed_requests += 1
                logging.error(f"Request failed for {customer_dict.get('customerID')}: {response.text}")
                
        except Exception as e:
            failed_requests += 1
            logging.error(f"Exception for {customer_dict.get('customerID')}: {str(e)}")

    # Save Results
    results_df = pd.DataFrame(results)
    results_df.to_csv('scored_customers.csv', index=False)
    
    # Log Stats
    avg_prob = sum(probabilities) / len(probabilities) if probabilities else 0
    logging.info(f"Total Requests: {total_requests}")
    logging.info(f"Failed Requests: {failed_requests}")
    logging.info(f"Average Churn Probability: {avg_prob:.2f}")
    logging.info("Batch job completed.")

if __name__ == '__main__':
    main()