# src/preprocessing/preprocess.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import logging
import joblib
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Complete preprocessing pipeline for fraud detection"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None
        self.is_fitted = False
    
    def load_data(self, filepath):
        """Load transaction data"""
        try:
            df = pd.read_csv(filepath, parse_dates=['timestamp'])
            logger.info(f"✅ Loaded {len(df)} transactions from {filepath}")
            logger.info(f"📊 Fraud rate: {df['is_fraud'].mean()*100:.2f}%")
            return df
        except Exception as e:
            logger.error(f"❌ Error loading data: {e}")
            return None
    
    def clean_data(self, df):
        """Clean and preprocess data"""
        logger.info("🔄 Cleaning data...")
        
        df = df.copy()
        
        # Handle missing values
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if df[col].dtype == 'object':
                    df[col].fillna(df[col].mode()[0], inplace=True)
                else:
                    df[col].fillna(df[col].median(), inplace=True)
        
        # Remove duplicates
        before = len(df)
        df = df.drop_duplicates(subset=['transaction_id'])
        logger.info(f"🗑️ Removed {before - len(df)} duplicates")
        
        # Create time-based features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        df['month'] = df['timestamp'].dt.month
        
        # Drop original timestamp
        df = df.drop(columns=['timestamp'])
        
        return df
    
    def create_features(self, df):
        """Create additional features for fraud detection"""
        logger.info("🔄 Creating features...")
        
        df = df.copy()
        
        # Ratio features
        df['amount_to_avg_ratio'] = df['amount'] / (df['avg_amount_last_day'] + 1)
        df['distance_to_amount_ratio'] = df['distance_from_home'] / (df['amount'] + 1)
        df['risk_to_amount_ratio'] = df['location_risk'] / (df['amount'] + 1)
        
        # Interaction features
        df['distance_x_risk'] = df['distance_from_home'] * df['location_risk']
        df['amount_x_frequency'] = df['amount'] * df['frequency_last_hour']
        df['attempts_x_amount'] = df['attempts_today'] * df['amount']
        
        # Time features
        df['late_night'] = ((df['hour_of_day'] >= 22) | (df['hour_of_day'] <= 5)).astype(int)
        df['unusual_hour'] = ((df['hour_of_day'] >= 1) & (df['hour_of_day'] <= 5)).astype(int)
        
        # Risk scores
        df['risk_score'] = (
            df['location_risk'] * 0.2 +
            df['merchant_risk'] * 0.3 +
            df['distance_from_home'] * 0.1 +
            df['amount'] / df['amount'].max() * 0.2 +
            df['frequency_last_hour'] * 0.1
        )
        
        # Flags
        df['high_amount_flag'] = (df['amount'] > df['amount'].quantile(0.95)).astype(int)
        df['high_risk_flag'] = (df['risk_score'] > df['risk_score'].quantile(0.95)).astype(int)
        df['new_card_risk'] = (df['card_age'] < 30).astype(int)
        
        logger.info(f"✅ Created {len(df.columns)} features")
        
        return df
    
    def encode_features(self, df, fit=True):
        """Encode categorical features"""
        logger.info("🔤 Encoding features...")
        
        df = df.copy()
        
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col == 'transaction_id':
                continue
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                df[col] = df[col].astype(str)
                unseen = ~df[col].isin(self.label_encoders[col].classes_)
                if unseen.any():
                    df.loc[unseen, col] = self.label_encoders[col].classes_[0]
                df[col] = self.label_encoders[col].transform(df[col])
        
        return df
    
    def scale_features(self, df, fit=True):
        """Scale numerical features"""
        logger.info("📊 Scaling features...")
        
        df = df.copy()
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col not in ['transaction_id', 'is_fraud']]
        
        if fit:
            df[numerical_cols] = self.scaler.fit_transform(df[numerical_cols])
            self.feature_columns = numerical_cols
            self.is_fitted = True
        else:
            df[numerical_cols] = self.scaler.transform(df[numerical_cols])
        
        return df
    
    def preprocess(self, df, target_col='is_fraud', fit=True):
        """Complete preprocessing pipeline"""
        logger.info("🚀 Running preprocessing pipeline...")
        
        df = self.clean_data(df)
        df = self.create_features(df)
        df = self.encode_features(df, fit)
        df = self.scale_features(df, fit)
        
        if target_col in df.columns:
            X = df.drop(columns=[target_col, 'transaction_id'])
            y = df[target_col]
            
            # Remove any remaining non-numeric columns
            X = X.select_dtypes(include=[np.number])
            
            logger.info(f"✅ Preprocessed {X.shape[0]} samples with {X.shape[1]} features")
            logger.info(f"📊 Fraud rate: {y.mean()*100:.2f}%")
            
            return X, y
        
        return df
    
    def save(self, filepath='models/preprocessor.pkl'):
        """Save preprocessor"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns
        }, filepath)
        logger.info(f"💾 Preprocessor saved to {filepath}")
    
    def load(self, filepath='models/preprocessor.pkl'):
        """Load preprocessor"""
        data = joblib.load(filepath)
        self.scaler = data['scaler']
        self.label_encoders = data['label_encoders']
        self.feature_columns = data['feature_columns']
        self.is_fitted = True
        logger.info(f"✅ Preprocessor loaded from {filepath}")