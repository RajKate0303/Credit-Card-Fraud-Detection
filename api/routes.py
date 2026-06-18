# api/routes.py
from flask import jsonify, request, render_template, send_file
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.database_manager import DatabaseManager
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

db = DatabaseManager()

# Load model and preprocessor
model_path = 'models/best_model.pkl'
preprocessor_path = 'models/preprocessor.pkl'

model = None
preprocessor_data = None

try:
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        logger.info("✅ Model loaded successfully")
    else:
        logger.warning("⚠️ Model not found. Run python main.py first.")
    
    if os.path.exists(preprocessor_path):
        preprocessor_data = joblib.load(preprocessor_path)
        logger.info("✅ Preprocessor loaded successfully")
    else:
        logger.warning("⚠️ Preprocessor not found. Run python main.py first.")
        
except Exception as e:
    logger.error(f"❌ Error loading models: {e}")

def preprocess_input(data):
    """Preprocess input data for prediction with ALL required features"""
    
    # Create DataFrame with basic data
    df = pd.DataFrame([data])
    
    # Add default values for missing fields
    defaults = {
        'is_weekend': 0,
        'time_since_last_transaction': 24,
        'frequency_last_hour': 1,
        'avg_amount_last_day': 50,
        'merchant_type': 1,
        'device_type': 0
    }
    
    for key, value in defaults.items():
        if key not in df.columns:
            df[key] = value
    
    # ---- CREATE ALL FEATURES THAT WERE CREATED DURING TRAINING ----
    
    # 1. Time features
    df['hour'] = df['hour_of_day']
    df['day_of_week'] = 1  # Default: Monday
    df['month'] = 6  # Default: June
    
    # 2. Ratio features
    df['amount_to_avg_ratio'] = df['amount'] / (df['avg_amount_last_day'] + 1)
    df['distance_to_amount_ratio'] = df['distance_from_home'] / (df['amount'] + 1)
    df['risk_to_amount_ratio'] = df['location_risk'] / (df['amount'] + 1)
    
    # 3. Interaction features
    df['distance_x_risk'] = df['distance_from_home'] * df['location_risk']
    df['amount_x_frequency'] = df['amount'] * df['frequency_last_hour']
    df['attempts_x_amount'] = df['attempts_today'] * df['amount']
    
    # 4. Time features
    df['late_night'] = ((df['hour_of_day'] >= 22) | (df['hour_of_day'] <= 5)).astype(int)
    df['unusual_hour'] = ((df['hour_of_day'] >= 1) & (df['hour_of_day'] <= 5)).astype(int)
    
    # 5. Risk scores
    df['risk_score'] = (
        df['location_risk'] * 0.2 +
        df['merchant_risk'] * 0.3 +
        df['distance_from_home'] * 0.1 +
        df['amount'] / 50000 * 0.2 +
        df['frequency_last_hour'] * 0.1
    )
    
    # 6. Flags
    df['high_amount_flag'] = (df['amount'] > 1000).astype(int)
    df['high_risk_flag'] = (df['risk_score'] > 70).astype(int)
    df['new_card_risk'] = (df['card_age'] < 30).astype(int)
    
    # Handle categorical columns if any label encoders exist
    if preprocessor_data and 'label_encoders' in preprocessor_data:
        label_encoders = preprocessor_data['label_encoders']
        for col, le in label_encoders.items():
            if col in df.columns:
                df[col] = df[col].astype(str)
                unseen = ~df[col].isin(le.classes_)
                if unseen.any():
                    df.loc[unseen, col] = le.classes_[0]
                df[col] = le.transform(df[col])
    
    # Select only numeric columns
    df = df.select_dtypes(include=[np.number])
    
    # Get feature columns from preprocessor
    if preprocessor_data and 'feature_columns' in preprocessor_data:
        feature_columns = preprocessor_data['feature_columns']
        
        # Add missing columns with default value 0
        for col in feature_columns:
            if col not in df.columns:
                df[col] = 0
        
        # Reorder columns to match training data
        df = df[feature_columns]
        
        # Scale features
        scaler = preprocessor_data['scaler']
        df[feature_columns] = scaler.transform(df[feature_columns])
    else:
        logger.warning("⚠️ No feature columns found in preprocessor")
    
    logger.info(f"✅ Preprocessed data shape: {df.shape}")
    logger.info(f"📋 Features: {list(df.columns)}")
    
    return df

def register_routes(app):
    """Register all routes with the Flask app"""
    
    @app.route('/')
    def index():
        return render_template('index.html')
    
    @app.route('/dashboard')
    def dashboard():
        return render_template('dashboard.html')
    
    @app.route('/history')
    def history():
        return render_template('history.html')
    
    @app.route('/api/predict', methods=['POST'])
    def predict():
        """Make fraud prediction"""
        try:
            data = request.json
            logger.info(f"📥 Received prediction request")
            
            # Generate transaction ID
            if not data.get('transaction_id'):
                data['transaction_id'] = f"TXN{datetime.now().strftime('%Y%m%d%H%M%S')}"
            
            # Check if model is loaded
            if model is None:
                return jsonify({
                    'success': False, 
                    'error': 'Model not loaded. Please run python main.py first.'
                }), 400
            
            # Preprocess input
            try:
                df = preprocess_input(data)
                logger.info(f"✅ Preprocessed data shape: {df.shape}")
            except Exception as e:
                logger.error(f"❌ Preprocessing error: {e}")
                import traceback
                traceback.print_exc()
                return jsonify({'success': False, 'error': f'Preprocessing error: {str(e)}'}), 400
            
            # Make prediction
            try:
                prediction = model.predict(df)[0]
                fraud_probability = float(model.predict_proba(df)[0][1])
                logger.info(f"✅ Prediction: {prediction}, Probability: {fraud_probability:.4f}")
            except Exception as e:
                logger.error(f"❌ Prediction error: {e}")
                return jsonify({'success': False, 'error': f'Prediction error: {str(e)}'}), 400
            
            # Get prediction label
            prediction_label = 'Fraud' if prediction == 1 else 'Legitimate'
            confidence = fraud_probability if prediction == 1 else (1 - fraud_probability)
            
            # Save to database
            try:
                db.save_transaction(data, prediction_label, fraud_probability)
                logger.info(f"✅ Transaction saved to database")
            except Exception as e:
                logger.warning(f"⚠️ Database save error: {e}")
            
            # Generate response
            response = {
                'success': True,
                'transaction_id': data['transaction_id'],
                'prediction': prediction_label,
                'fraud_probability': fraud_probability,
                'confidence': confidence,
                'is_fraud': bool(prediction == 1),
                'risk_level': 'High' if fraud_probability > 0.7 else 'Medium' if fraud_probability > 0.4 else 'Low',
                'timestamp': datetime.now().isoformat()
            }
            
            if prediction == 1:
                response['suggestion'] = '⚠️ This transaction appears fraudulent! Consider blocking this transaction and contacting the cardholder.'
            
            return jsonify(response)
            
        except Exception as e:
            logger.error(f"❌ Prediction error: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'success': False, 'error': str(e)}), 400
    
    @app.route('/api/stats')
    def get_stats():
        try:
            stats = db.get_statistics()
            distribution = {}
            for pred, count in stats.get('prediction_distribution', []):
                distribution[pred] = count
            
            return jsonify({
                'total_transactions': stats.get('total_transactions', 0),
                'fraud_predictions': stats.get('fraud_predictions', 0),
                'avg_fraud_probability': stats.get('avg_fraud_probability', 0),
                'prediction_distribution': distribution
            })
        except Exception as e:
            logger.error(f"❌ Stats error: {e}")
            return jsonify({'error': str(e)}), 400
    
    @app.route('/api/transactions')
    def get_transactions():
        try:
            limit = request.args.get('limit', 100, type=int)
            df = db.get_transactions(limit)
            if df.empty:
                return jsonify([])
            return jsonify(df.to_dict('records'))
        except Exception as e:
            logger.error(f"❌ Transactions error: {e}")
            return jsonify({'error': str(e)}), 400
    
    @app.route('/api/feedback', methods=['POST'])
    def add_feedback():
        try:
            data = request.json
            success = db.add_feedback(
                data.get('transaction_id'),
                data.get('is_correct'),
                data.get('actual_label'),
                data.get('feedback_text', '')
            )
            return jsonify({'success': success})
        except Exception as e:
            logger.error(f"❌ Feedback error: {e}")
            return jsonify({'success': False, 'error': str(e)}), 400
    
    @app.route('/api/export')
    def export_transactions():
        try:
            df = db.get_transactions(limit=1000)
            if not df.empty:
                os.makedirs('reports', exist_ok=True)
                filename = f'reports/transactions_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
                df.to_csv(filename, index=False)
                return send_file(filename, as_attachment=True)
            return jsonify({'error': 'No data to export'}), 404
        except Exception as e:
            logger.error(f"❌ Export error: {e}")
            return jsonify({'error': str(e)}), 400
    
    @app.route('/health')
    def health_check():
        return jsonify({
            'status': 'healthy',
            'model_loaded': model is not None,
            'database': os.path.exists('data/database/fraud_detection.db')
        })