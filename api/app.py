# api/app.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, render_template
from flask_cors import CORS
from api.routes import register_routes
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, 
    template_folder='../frontend/templates',
    static_folder='../frontend/static'
)
CORS(app)

# Register all routes
register_routes(app)

@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

if __name__ == '__main__':
    logger.info("🚀 Starting Credit Card Fraud Detection API...")
    logger.info("📍 Visit http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)