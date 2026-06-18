# src/database_manager.py
import sqlite3
import pandas as pd
from datetime import datetime
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatabaseManager:
    """Manage database operations for fraud detection"""
    
    def __init__(self, db_path='data/database/fraud_detection.db'):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._create_tables()
    
    def _create_tables(self):
        """Create database tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Transactions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT UNIQUE,
                amount REAL,
                distance_from_home REAL,
                location_risk REAL,
                merchant_risk REAL,
                card_age INTEGER,
                attempts_today INTEGER,
                hour_of_day INTEGER,
                is_weekend INTEGER,
                prediction TEXT,
                fraud_probability REAL,
                is_fraud INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # User feedback table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT,
                is_correct INTEGER,
                actual_label INTEGER,
                feedback_text TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (transaction_id) REFERENCES transactions(transaction_id)
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info("✅ Database tables created successfully")
    
    def save_transaction(self, data, prediction, fraud_probability, is_fraud=None):
        """Save transaction with prediction"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO transactions (
                    transaction_id, amount, distance_from_home, location_risk,
                    merchant_risk, card_age, attempts_today, hour_of_day,
                    is_weekend, prediction, fraud_probability, is_fraud
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                data.get('transaction_id', f"TXN{datetime.now().strftime('%Y%m%d%H%M%S')}"),
                data.get('amount'),
                data.get('distance_from_home'),
                data.get('location_risk'),
                data.get('merchant_risk'),
                data.get('card_age'),
                data.get('attempts_today'),
                data.get('hour_of_day'),
                data.get('is_weekend', 0),
                prediction,
                fraud_probability,
                is_fraud if is_fraud is not None else (1 if prediction == 'Fraud' else 0)
            ))
            conn.commit()
            logger.info(f"✅ Transaction saved: {data.get('transaction_id')}")
            return True
        except Exception as e:
            logger.error(f"❌ Error saving transaction: {e}")
            return False
        finally:
            conn.close()
    
    def get_transactions(self, limit=100):
        """Get recent transactions"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query(
            f"SELECT * FROM transactions ORDER BY created_at DESC LIMIT {limit}",
            conn
        )
        conn.close()
        return df
    
    def get_statistics(self):
        """Get statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        stats = {}
        
        cursor.execute("SELECT COUNT(*) FROM transactions")
        stats['total_transactions'] = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM transactions WHERE prediction = 'Fraud'")
        stats['fraud_predictions'] = cursor.fetchone()[0]
        
        cursor.execute("SELECT AVG(fraud_probability) FROM transactions WHERE prediction = 'Fraud'")
        stats['avg_fraud_probability'] = cursor.fetchone()[0] or 0
        
        cursor.execute("SELECT prediction, COUNT(*) FROM transactions GROUP BY prediction")
        stats['prediction_distribution'] = cursor.fetchall()
        
        conn.close()
        return stats
    
    def add_feedback(self, transaction_id, is_correct, actual_label, feedback_text=''):
        """Add user feedback"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT INTO feedback (
                    transaction_id, is_correct, actual_label, feedback_text
                ) VALUES (?, ?, ?, ?)
            ''', (transaction_id, is_correct, actual_label, feedback_text))
            conn.commit()
            logger.info(f"✅ Feedback added for {transaction_id}")
            return True
        except Exception as e:
            logger.error(f"❌ Error adding feedback: {e}")
            return False
        finally:
            conn.close()