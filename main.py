# main.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.preprocessing.preprocess import DataPreprocessor
from src.models.train_model import FraudDetector
import logging
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    logger.info("="*60)
    logger.info("🚀 CREDIT CARD FRAUD DETECTION PIPELINE")
    logger.info("="*60)
    
    # Step 1: Load data
    logger.info("\n📂 Step 1: Loading Data")
    preprocessor = DataPreprocessor()
    
    if not os.path.exists('data/raw/credit_card_transactions.csv'):
        logger.info("📊 Generating sample data...")
        from data.raw.generate_fraud_data import generate_fraud_data
        os.makedirs('data/raw', exist_ok=True)
        df = generate_fraud_data(10000)
        df.to_csv('data/raw/credit_card_transactions.csv', index=False)
    
    df = preprocessor.load_data('data/raw/credit_card_transactions.csv')
    if df is None:
        logger.error("❌ Failed to load data")
        return
    
    # Step 2: Preprocess
    logger.info("\n🔧 Step 2: Preprocessing Data")
    X, y = preprocessor.preprocess(df, target_col='is_fraud', fit=True)
    logger.info(f"✅ Preprocessed: {X.shape[0]} samples, {X.shape[1]} features")
    
    # Step 3: Split data
    logger.info("\n📊 Step 3: Splitting Data")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    logger.info(f"✅ Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    logger.info(f"   Train fraud rate: {y_train.mean()*100:.2f}%")
    logger.info(f"   Val fraud rate: {y_val.mean()*100:.2f}%")
    logger.info(f"   Test fraud rate: {y_test.mean()*100:.2f}%")
    
    # Step 4: Train models
    logger.info("\n🤖 Step 4: Training Models")
    detector = FraudDetector()
    detector.train_models(X_train, y_train, X_val, y_val)
    
    # Step 5: Evaluate
    logger.info("\n📊 Step 5: Model Evaluation")
    metrics, cm = detector.evaluate(X_test, y_test)
    
    # Step 6: Save model
    logger.info("\n💾 Step 6: Saving Model")
    os.makedirs('models', exist_ok=True)
    detector.save_model('models/best_model.pkl')
    preprocessor.save('models/preprocessor.pkl')
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("✅ PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info(f"📊 PRECISION: {metrics['precision']:.4f}")
    logger.info(f"📊 RECALL: {metrics['recall']:.4f}")
    logger.info(f"📊 F1-SCORE: {metrics['f1']:.4f}")
    logger.info(f"📊 ROC-AUC: {metrics['roc_auc']:.4f}")
    logger.info("="*60)
    
    return metrics

if __name__ == "__main__":
    main()