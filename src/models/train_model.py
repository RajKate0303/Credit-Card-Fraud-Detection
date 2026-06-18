# src/models/train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                           confusion_matrix, classification_report, roc_auc_score)
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib
import logging
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FraudDetector:
    """Fraud detection model with imbalance handling"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.results = {}
        self.cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    
    def create_imbalance_pipeline(self, model, sampling_strategy='auto'):
        """Create pipeline with imbalance handling"""
        return ImbPipeline([
            ('sampler', RandomUnderSampler(random_state=self.random_state, sampling_strategy=sampling_strategy)),
            ('classifier', model)
        ])
    
    def initialize_models(self):
        """Initialize models with imbalance handling"""
        logger.info("🤖 Initializing models...")
        
        base_models = {
            'logistic_regression': LogisticRegression(
                max_iter=1000, 
                class_weight='balanced',
                random_state=self.random_state
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                class_weight='balanced',
                random_state=self.random_state,
                n_jobs=-1
            ),
            'xgboost': XGBClassifier(
                n_estimators=100,
                scale_pos_weight=10,
                random_state=self.random_state,
                use_label_encoder=False,
                eval_metric='logloss'
            ),
            'lightgbm': LGBMClassifier(
                n_estimators=100,
                class_weight='balanced',
                random_state=self.random_state,
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=100,
                random_state=self.random_state
            )
        }
        
        for name, model in base_models.items():
            self.models[name] = self.create_imbalance_pipeline(model)
    
    def train_models(self, X_train, y_train, X_val=None, y_val=None):
        """Train all models with cross-validation"""
        logger.info("🚀 Starting model training...")
        self.initialize_models()
        
        for name, pipeline in self.models.items():
            logger.info(f"📊 Training {name}...")
            start_time = datetime.now()
            
            cv_scores = cross_val_score(pipeline, X_train, y_train, cv=self.cv, scoring='precision')
            
            pipeline.fit(X_train, y_train)
            
            if X_val is not None and y_val is not None:
                y_pred = pipeline.predict(X_val)
                val_precision = precision_score(y_val, y_pred)
                val_recall = recall_score(y_val, y_pred)
                val_f1 = f1_score(y_val, y_pred)
            else:
                val_precision = cv_scores.mean()
                val_recall = cv_scores.mean()
                val_f1 = cv_scores.mean()
            
            self.results[name] = {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'val_precision': val_precision,
                'val_recall': val_recall,
                'val_f1': val_f1,
                'pipeline': pipeline,
                'training_time': (datetime.now() - start_time).total_seconds()
            }
            
            logger.info(f"   ✓ CV Precision: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
            logger.info(f"   ✓ Validation Precision: {val_precision:.4f}")
        
        self.best_model_name = max(self.results, key=lambda x: self.results[x]['val_precision'])
        self.best_model = self.results[self.best_model_name]['pipeline']
        logger.info(f"🏆 Best model: {self.best_model_name} with precision {self.results[self.best_model_name]['val_precision']:.4f}")
        
        return self.best_model
    
    def evaluate(self, X_test, y_test):
        """Evaluate model on test data"""
        logger.info("📊 Evaluating model...")
        
        y_pred = self.best_model.predict(X_test)
        y_proba = self.best_model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
        
        logger.info("\n📈 Performance Metrics:")
        for metric, value in metrics.items():
            logger.info(f"   {metric}: {value:.4f}")
        
        cm = confusion_matrix(y_test, y_pred)
        logger.info(f"\n📊 Confusion Matrix:\n{cm}")
        logger.info(f"\n📋 Classification Report:\n{classification_report(y_test, y_pred)}")
        
        # Plot confusion matrix
        self.plot_confusion_matrix(y_test, y_pred)
        
        return metrics, cm
    
    def plot_confusion_matrix(self, y_test, y_pred, save_path='models/confusion_matrix.png'):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix - Fraud Detection', fontsize=14, fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filepath='models/best_model.pkl'):
        """Save best model"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.best_model, filepath)
        logger.info(f"💾 Model saved to {filepath}")
        
        results_df = pd.DataFrame(self.results).T
        results_df.to_csv('models/training_results.csv')
        logger.info(f"📊 Results saved to models/training_results.csv")