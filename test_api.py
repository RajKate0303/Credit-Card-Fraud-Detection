# test_api.py
import requests
import json

url = 'http://localhost:5000/api/predict'

data = {
    "amount": 100,
    "distance_from_home": 50,
    "location_risk": 50,
    "merchant_risk": 50,
    "card_age": 100,
    "attempts_today": 1,
    "hour_of_day": 14,
    "is_weekend": 0,
    "time_since_last_transaction": 24,
    "frequency_last_hour": 1,
    "avg_amount_last_day": 50,
    "merchant_type": 1,
    "device_type": 0
}

print("📤 Testing API with data:")
print(json.dumps(data, indent=2))
print()

try:
    response = requests.post(url, json=data, timeout=10)
    print(f"📥 Status Code: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print("✅ Success!")
        print(json.dumps(result, indent=2))
    else:
        print(f"❌ Error: {response.text}")
        
except requests.exceptions.ConnectionError:
    print("❌ Connection Error: Make sure the API is running!")
    print("   Run: python api/app.py")
except requests.exceptions.Timeout:
    print("❌ Timeout Error: Server is not responding")
except Exception as e:
    print(f"❌ Error: {e}")