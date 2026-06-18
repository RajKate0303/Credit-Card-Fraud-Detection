# data/raw/generate_fraud_data.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_fraud_data(n_transactions=10000):
    """Generate realistic credit card transaction data with fraud cases"""
    
    np.random.seed(42)
    random.seed(42)
    
    print("📊 Generating credit card transaction data...")
    
    # Transaction IDs
    transaction_ids = [f'TXN{str(i).zfill(6)}' for i in range(1, n_transactions + 1)]
    
    # Time (last 30 days)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    timestamps = [start_date + timedelta(seconds=random.randint(0, 2592000)) for _ in range(n_transactions)]
    
    # Amount (log-normal distribution - typical for transactions)
    amounts = np.random.lognormal(mean=4.5, sigma=1.2, size=n_transactions)
    amounts = amounts.clip(0.5, 50000).round(2)
    
    # Features
    # 1. Transaction distance from home (0-500 km)
    distance_from_home = np.random.exponential(scale=50, size=n_transactions).clip(0, 500).round(1)
    
    # 2. Transaction location (0-100, where higher = more risky location)
    location_risk = np.random.beta(a=2, b=5, size=n_transactions) * 100
    
    # 3. Time since last transaction (hours, 0-168)
    time_since_last = np.random.exponential(scale=24, size=n_transactions).clip(0, 168).round(1)
    
    # 4. Transaction frequency in last hour (0-10)
    freq_last_hour = np.random.poisson(lam=0.5, size=n_transactions).clip(0, 10)
    
    # 5. Average transaction amount in last day
    avg_amount_last_day = np.random.lognormal(mean=3.5, sigma=1.0, size=n_transactions).round(2)
    
    # 6. Card age (days, 0-365)
    card_age = np.random.randint(1, 366, size=n_transactions)
    
    # 7. Merchant type (0-4)
    merchant_type = np.random.choice([0, 1, 2, 3, 4], n_transactions, p=[0.25, 0.20, 0.20, 0.20, 0.15])
    
    # 8. Device type (0=Mobile, 1=Desktop, 2=Tablet)
    device_type = np.random.choice([0, 1, 2], n_transactions, p=[0.6, 0.3, 0.1])
    
    # 9. Is weekend (0=No, 1=Yes)
    is_weekend = np.random.choice([0, 1], n_transactions, p=[0.7, 0.3])
    
    # 10. Hour of day (0-23)
    hour_of_day = np.random.randint(0, 24, n_transactions)
    
    # 11. Number of previous transaction attempts today
    attempts_today = np.random.poisson(lam=0.8, size=n_transactions).clip(0, 10)
    
    # 12. Merchant risk score (0-100)
    merchant_risk = np.random.beta(a=1.5, b=3, size=n_transactions) * 100
    
    # Generate fraud labels (with realistic patterns)
    # Base fraud rate: ~0.5%
    fraud_prob = np.zeros(n_transactions)
    
    # High amount fraud (amount > 3x average)
    high_amount = amounts > (amounts.mean() * 3)
    fraud_prob[high_amount] += 0.3
    
    # Distance from home + location risk
    high_risk_location = (distance_from_home > 100) & (location_risk > 70)
    fraud_prob[high_risk_location] += 0.25
    
    # Unusual time (2-4 AM) + high amount
    unusual_time = (hour_of_day >= 2) & (hour_of_day <= 4)
    fraud_prob[unusual_time & high_amount] += 0.2
    
    # High frequency + high amount
    high_freq = freq_last_hour > 3
    fraud_prob[high_freq & high_amount] += 0.15
    
    # New card + high amount + distance from home
    new_card = card_age < 30
    fraud_prob[new_card & high_amount & (distance_from_home > 200)] += 0.15
    
    # Weekend + high amount + high merchant risk
    weekend_risk = (is_weekend == 1) & (merchant_risk > 80) & high_amount
    fraud_prob[weekend_risk] += 0.2
    
    # Multiple attempts today + high amount
    many_attempts = attempts_today > 3
    fraud_prob[many_attempts & high_amount] += 0.2
    
    # Normalize probabilities and add noise
    fraud_prob = fraud_prob / fraud_prob.max() if fraud_prob.max() > 0 else fraud_prob
    fraud_prob = fraud_prob + np.random.normal(0, 0.05, n_transactions)
    fraud_prob = fraud_prob.clip(0, 1)
    
    # Generate fraud labels
    is_fraud = np.random.random(n_transactions) < fraud_prob
    is_fraud = is_fraud.astype(int)
    
    # Ensure minimum fraud rate (0.5%)
    if is_fraud.sum() < n_transactions * 0.005:
        fraud_indices = np.random.choice(n_transactions, int(n_transactions * 0.005) + 1, replace=False)
        is_fraud[fraud_indices] = 1
    
    # Create DataFrame
    df = pd.DataFrame({
        'transaction_id': transaction_ids,
        'timestamp': timestamps,
        'amount': amounts,
        'distance_from_home': distance_from_home,
        'location_risk': location_risk.round(1),
        'time_since_last_transaction': time_since_last,
        'frequency_last_hour': freq_last_hour,
        'avg_amount_last_day': avg_amount_last_day,
        'card_age': card_age,
        'merchant_type': merchant_type,
        'device_type': device_type,
        'is_weekend': is_weekend,
        'hour_of_day': hour_of_day,
        'attempts_today': attempts_today,
        'merchant_risk': merchant_risk.round(1),
        'is_fraud': is_fraud
    })
    
    # Add some missing values
    mask = np.random.random(df.shape) < 0.02
    df = df.mask(mask)
    
    print(f"✅ Generated {len(df)} transactions")
    print(f"📊 Fraud transactions: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.2f}%)")
    
    return df

if __name__ == "__main__":
    df = generate_fraud_data(10000)
    df.to_csv('credit_card_transactions.csv', index=False)
    print("\n📈 Sample data:")
    print(df.head())
    print("\n🔍 Missing values:")
    print(df.isnull().sum())