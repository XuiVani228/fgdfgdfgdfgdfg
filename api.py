"""
REST API for Drivee Smart Assistant
Provides endpoints for mobile app integration
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from datetime import datetime
import joblib
from typing import Dict, List
import os

# Import our modules
from ml_model import BidPredictor
from price_optimizer import PriceOptimizer
from personalized_recommender import PersonalizedRecommender
from utils import load_data, preprocess_data

app = Flask(__name__)
CORS(app)  # Enable CORS for mobile app

# Global variables for models
predictor = None
optimizer = None
recommender = None
data = None

def initialize_models():
    """Initialize ML models and load data"""
    global predictor, optimizer, recommender, data
    
    try:
        # Load data
        data = load_data('attached_assets/train_1760716311906.csv')
        
        # Initialize and train predictor
        X, y = preprocess_data(data)
        predictor = BidPredictor()
        predictor.train(X, y)
        
        # Initialize optimizer
        optimizer = PriceOptimizer()
        optimizer.set_predictor(predictor)
        
        # Initialize personalized recommender
        recommender = PersonalizedRecommender(predictor)
        recommender.build_all_driver_profiles(data)
        
        print("✓ Models initialized successfully")
        return True
    except Exception as e:
        print(f"✗ Error initializing models: {str(e)}")
        return False

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': predictor is not None
    })

@app.route('/api/v1/predict', methods=['POST'])
def predict_probability():
    """
    Predicts probability of bid acceptance
    
    Request body:
    {
        "price_start_local": 300,
        "price_bid_local": 350,
        "distance_in_meters": 5000,
        "duration_in_seconds": 600,
        "driver_rating": 4.8,
        "pickup_in_meters": 1000,
        "hour": 12,
        "dow": 1
    }
    """
    if not predictor:
        return jsonify({'error': 'Model not initialized'}), 500
    
    try:
        data = request.json
        
        # Validate required fields
        required_fields = ['price_start_local', 'price_bid_local', 'distance_in_meters', 
                          'duration_in_seconds', 'driver_rating']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Add default values
        data.setdefault('pickup_in_meters', 1000)
        data.setdefault('hour', datetime.now().hour)
        data.setdefault('dow', datetime.now().weekday())
        
        # Calculate price increase
        data['price_increase_pct'] = ((data['price_bid_local'] - data['price_start_local']) / 
                                      data['price_start_local']) * 100
        
        # Predict
        probability = predictor.predict_probability(data)
        
        return jsonify({
            'probability': float(probability),
            'confidence': 'high' if abs(probability - 0.5) > 0.2 else 'medium',
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/v1/optimize-price', methods=['POST'])
def optimize_price():
    """
    Finds optimal price for an order
    
    Request body:
    {
        "price_start_local": 300,
        "distance_in_meters": 5000,
        "duration_in_seconds": 600,
        "driver_rating": 4.8,
        "pickup_in_meters": 1000,
        "hour": 12,
        "dow": 1
    }
    """
    if not optimizer:
        return jsonify({'error': 'Optimizer not initialized'}), 500
    
    try:
        data = request.json
        
        # Validate
        if 'price_start_local' not in data:
            return jsonify({'error': 'Missing price_start_local'}), 400
        
        # Add defaults
        data.setdefault('distance_in_meters', 5000)
        data.setdefault('duration_in_seconds', 600)
        data.setdefault('driver_rating', 4.8)
        data.setdefault('pickup_in_meters', 1000)
        data.setdefault('hour', datetime.now().hour)
        data.setdefault('dow', datetime.now().weekday())
        
        # Optimize
        optimal_price, analysis = optimizer.optimize_price(data, data['price_start_local'])
        
        return jsonify({
            'optimal_price': float(optimal_price),
            'expected_revenue': float(analysis['optimal']['expected_revenue']),
            'probability': float(analysis['optimal']['probability']),
            'conservative_price': float(analysis['conservative']['price']),
            'risky_price': float(analysis['risky']['price']),
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/v1/recommendations', methods=['POST'])
def get_recommendations():
    """
    Gets three price recommendations (conservative, optimal, risky)
    
    Request body: Same as /api/v1/optimize-price
    """
    if not optimizer:
        return jsonify({'error': 'Optimizer not initialized'}), 500
    
    try:
        data = request.json
        
        # Add defaults
        data.setdefault('distance_in_meters', 5000)
        data.setdefault('duration_in_seconds', 600)
        data.setdefault('driver_rating', 4.8)
        data.setdefault('pickup_in_meters', 1000)
        data.setdefault('hour', datetime.now().hour)
        data.setdefault('dow', datetime.now().weekday())
        
        # Get recommendations
        recommendations = optimizer.get_price_recommendations(data, data['price_start_local'])
        
        # Format response
        response = {
            'recommendations': {
                'conservative': {
                    'price': float(recommendations['conservative']['price']),
                    'probability': float(recommendations['conservative']['probability']),
                    'expected_revenue': float(recommendations['conservative']['expected_revenue']),
                    'confidence': recommendations['conservative']['confidence_level']
                },
                'optimal': {
                    'price': float(recommendations['optimal']['price']),
                    'probability': float(recommendations['optimal']['probability']),
                    'expected_revenue': float(recommendations['optimal']['expected_revenue']),
                    'confidence': recommendations['optimal']['confidence_level']
                },
                'risky': {
                    'price': float(recommendations['risky']['price']),
                    'probability': float(recommendations['risky']['probability']),
                    'expected_revenue': float(recommendations['risky']['expected_revenue']),
                    'confidence': recommendations['risky']['confidence_level']
                }
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/v1/personalized-recommendation', methods=['POST'])
def get_personalized_recommendation():
    """
    Gets personalized recommendation for a driver
    
    Request body:
    {
        "driver_id": 123456,
        "price_start_local": 300,
        "distance_in_meters": 5000,
        ...
    }
    """
    if not recommender:
        return jsonify({'error': 'Recommender not initialized'}), 500
    
    try:
        data = request.json
        
        if 'driver_id' not in data:
            return jsonify({'error': 'Missing driver_id'}), 400
        
        driver_id = data.pop('driver_id')
        
        # Add defaults
        data.setdefault('distance_in_meters', 5000)
        data.setdefault('duration_in_seconds', 600)
        data.setdefault('driver_rating', 4.8)
        data.setdefault('pickup_in_meters', 1000)
        data.setdefault('hour', datetime.now().hour)
        data.setdefault('dow', datetime.now().weekday())
        
        # Get personalized recommendation
        recommendation = recommender.get_personalized_recommendation(driver_id, data)
        
        return jsonify({
            'driver_id': driver_id,
            'recommended_price': float(recommendation['recommended_price']),
            'probability': float(recommendation['probability']),
            'expected_revenue': float(recommendation['expected_revenue']),
            'driver_acceptance_rate': float(recommendation['driver_acceptance_rate']) if recommendation['driver_acceptance_rate'] else None,
            'risk_profile': recommendation['driver_risk_profile'],
            'conditions_favorable': recommendation['conditions_favorable'],
            'reasoning': recommendation['reasoning'],
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/v1/driver-insights/<int:driver_id>', methods=['GET'])
def get_driver_insights(driver_id):
    """Gets insights and statistics for a driver"""
    if not recommender:
        return jsonify({'error': 'Recommender not initialized'}), 500
    
    try:
        insights = recommender.get_driver_insights(driver_id)
        
        if 'error' in insights:
            return jsonify(insights), 404
        
        # Format profile for JSON
        profile = insights['profile']
        recommendations = insights['recommendations']
        
        response = {
            'driver_id': driver_id,
            'profile': {
                'total_bids': profile['total_bids'],
                'acceptance_rate': float(profile['acceptance_rate']),
                'avg_bid_price': float(profile['avg_bid_price']),
                'avg_price_increase_pct': float(profile['avg_price_increase_pct']),
                'risk_profile': profile['risk_profile'],
                'rating': float(profile['rating']),
                'active_hours': profile['active_hours']
            },
            'recommendations': {
                'improvement_tips': recommendations['improve_acceptance'],
                'optimal_conditions': recommendations['optimal_conditions'],
                'suggested_adjustments': recommendations['suggested_adjustments']
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/v1/batch-predict', methods=['POST'])
def batch_predict():
    """
    Batch prediction for multiple orders
    
    Request body:
    {
        "orders": [
            {
                "price_start_local": 300,
                "price_bid_local": 350,
                ...
            },
            ...
        ]
    }
    """
    if not predictor:
        return jsonify({'error': 'Model not initialized'}), 500
    
    try:
        data = request.json
        
        if 'orders' not in data:
            return jsonify({'error': 'Missing orders array'}), 400
        
        orders = data['orders']
        predictions = []
        
        for order in orders:
            # Add price increase
            order['price_increase_pct'] = ((order['price_bid_local'] - order['price_start_local']) / 
                                          order['price_start_local']) * 100
            
            probability = predictor.predict_probability(order)
            
            predictions.append({
                'order': order,
                'probability': float(probability),
                'expected_revenue': float(order['price_bid_local'] * probability)
            })
        
        return jsonify({
            'predictions': predictions,
            'count': len(predictions),
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/v1/model-info', methods=['GET'])
def get_model_info():
    """Returns information about the ML model"""
    if not predictor:
        return jsonify({'error': 'Model not initialized'}), 500
    
    try:
        return jsonify({
            'model_type': predictor.best_model_name if hasattr(predictor, 'best_model_name') else 'unknown',
            'metrics': {
                'accuracy': float(predictor.accuracy),
                'precision': float(predictor.precision),
                'recall': float(predictor.recall),
                'roc_auc': float(predictor.roc_auc)
            },
            'feature_count': len(predictor.feature_names) if predictor.feature_names else 0,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("Initializing Drivee Smart Assistant API...")
    
    if initialize_models():
        print("Starting API server on port 8000...")
        app.run(host='0.0.0.0', port=8000, debug=False)
    else:
        print("Failed to initialize models. Exiting.")
