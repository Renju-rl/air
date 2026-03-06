from flask import Flask, request, jsonify
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
import logging

# ============================================
# INITIALIZE FLASK APP
# ============================================
app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================
# LOAD TRAINED MODEL AND ENCODERS WITH PICKLE
# ============================================
print("=" * 80)
print("LOADING MODEL AND ENCODERS WITH PICKLE")
print("=" * 80)

try:
    # Load the trained model
    print("\nLoading model...")
    with open('airbnb_price_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("✓ Model loaded successfully")
    
    # Load label encoders
    print("Loading label encoders...")
    with open('le_room_type.pkl', 'rb') as f:
        le_room_type = pickle.load(f)
    print("✓ Room Type encoder loaded")
    
    with open('le_property_type.pkl', 'rb') as f:
        le_property_type = pickle.load(f)
    print("✓ Property Type encoder loaded")
    
    with open('le_neighbourhood.pkl', 'rb') as f:
        le_neighbourhood = pickle.load(f)
    print("✓ Neighbourhood encoder loaded")
    
    with open('le_review_bin.pkl', 'rb') as f:
        le_review_bin = pickle.load(f)
    print("✓ Review Bin encoder loaded")
    
    print("\n✓ All encoders loaded successfully")
    print("=" * 80)
    
except FileNotFoundError as e:
    print(f"✗ Error: {str(e)}")
    print("✗ Make sure all .pkl files are in the same directory as app.py")
    model = None
except Exception as e:
    print(f"✗ Error loading model: {str(e)}")
    model = None

# ============================================
# ROUTE 1: HOME
# ============================================
@app.route('/', methods=['GET'])
def home():
    """
    Home endpoint - returns API information
    """
    return jsonify({
        'message': 'Airbnb Price Prediction API',
        'version': '1.0',
        'model_type': 'Random Forest Regressor',
        'endpoints': {
            'health': '/health (GET)',
            'predict': '/predict (POST)'
        }
    }), 200

# ============================================
# ROUTE 2: HEALTH CHECK
# ============================================
@app.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint - verify model is loaded
    """
    if model is not None:
        return jsonify({
            'status': 'healthy',
            'model_loaded': True,
            'message': 'Model is ready for predictions'
        }), 200
    else:
        return jsonify({
            'status': 'unhealthy',
            'model_loaded': False,
            'message': 'Model failed to load'
        }), 500

# ============================================
# ROUTE 3: PREDICT (MAIN ENDPOINT)
# ============================================
@app.route('/predict', methods=['POST'])
def predict():
    """
    Main prediction endpoint for Airbnb price prediction
    
    Expected JSON input:
    {
        "neighbourhood": "Brooklyn",
        "room_type": "Entire home/apt",
        "property_type": "Apartment",
        "beds": 2,
        "review_scores_rating": 4.8,
        "review_scores_rating_bin": "4.5-5.0",
        "number_of_reviews": 50,
        "host_tenure_days": 1500
    }
    
    Returns:
    {
        "success": true,
        "predicted_price": 250.50,
        "currency": "USD",
        "confidence": "High",
        "input_features": {...},
        "message": "Prediction successful"
    }
    """
    
    try:
        # ============================================
        # 1. GET AND VALIDATE INPUT DATA
        # ============================================
        data = request.get_json()
        
        # Check if data is provided
        if not data:
            return jsonify({
                'success': False,
                'error': 'No data provided',
                'message': 'Please provide input data in JSON format'
            }), 400
        
        logger.info(f"Received prediction request with data: {data}")
        
        # ============================================
        # 2. CHECK REQUIRED FEATURES
        # ============================================
        required_features = [
            'neighbourhood', 'room_type', 'property_type', 'beds',
            'review_scores_rating', 'review_scores_rating_bin',
            'number_of_reviews', 'host_tenure_days'
        ]
        
        # Check if all required features are provided
        missing_features = [f for f in required_features if f not in data]
        if missing_features:
            return jsonify({
                'success': False,
                'error': 'Missing required features',
                'missing_features': missing_features,
                'required_features': required_features
            }), 400
        
        logger.info("All required features present")
        
        # ============================================
        # 3. ENCODE CATEGORICAL FEATURES
        # ============================================
        try:
            # Encode neighbourhood
            neighbourhood_encoded = le_neighbourhood.transform([data['neighbourhood']])[0]
            logger.info(f"Neighbourhood '{data['neighbourhood']}' encoded to {neighbourhood_encoded}")
            
        except ValueError:
            return jsonify({
                'success': False,
                'error': 'Invalid neighbourhood',
                'provided': data['neighbourhood'],
                'valid_options': list(le_neighbourhood.classes_)
            }), 400
        
        try:
            # Encode room type
            room_type_encoded = le_room_type.transform([data['room_type']])[0]
            logger.info(f"Room Type '{data['room_type']}' encoded to {room_type_encoded}")
            
        except ValueError:
            return jsonify({
                'success': False,
                'error': 'Invalid room type',
                'provided': data['room_type'],
                'valid_options': list(le_room_type.classes_)
            }), 400
        
        try:
            # Encode property type
            property_type_encoded = le_property_type.transform([data['property_type']])[0]
            logger.info(f"Property Type '{data['property_type']}' encoded to {property_type_encoded}")
            
        except ValueError:
            return jsonify({
                'success': False,
                'error': 'Invalid property type',
                'provided': data['property_type'],
                'valid_options': list(le_property_type.classes_)
            }), 400
        
        try:
            # Encode review scores rating bin
            review_bin_encoded = le_review_bin.transform([data['review_scores_rating_bin']])[0]
            logger.info(f"Review Bin '{data['review_scores_rating_bin']}' encoded to {review_bin_encoded}")
            
        except ValueError:
            return jsonify({
                'success': False,
                'error': 'Invalid review scores rating bin',
                'provided': data['review_scores_rating_bin'],
                'valid_options': list(le_review_bin.classes_)
            }), 400
        
        logger.info("All categorical features encoded successfully")
        
        # ============================================
        # 4. VALIDATE AND CONVERT NUMERICAL FEATURES
        # ============================================
        try:
            beds = float(data['beds'])
            review_scores_rating = float(data['review_scores_rating'])
            number_of_reviews = float(data['number_of_reviews'])
            host_tenure_days = float(data['host_tenure_days'])
            
            # Validate ranges
            if beds < 0 or beds > 20:
                return jsonify({
                    'success': False,
                    'error': 'Invalid beds value',
                    'provided': beds,
                    'valid_range': '0-20'
                }), 400
            
            if review_scores_rating < 0 or review_scores_rating > 5:
                return jsonify({
                    'success': False,
                    'error': 'Invalid review scores rating',
                    'provided': review_scores_rating,
                    'valid_range': '0-5'
                }), 400
            
            if number_of_reviews < 0 or number_of_reviews > 1000:
                return jsonify({
                    'success': False,
                    'error': 'Invalid number of reviews',
                    'provided': number_of_reviews,
                    'valid_range': '0-1000'
                }), 400
            
            if host_tenure_days < 0 or host_tenure_days > 15000:
                return jsonify({
                    'success': False,
                    'error': 'Invalid host tenure days',
                    'provided': host_tenure_days,
                    'valid_range': '0-15000'
                }), 400
            
            logger.info("All numerical features validated successfully")
            
        except ValueError as e:
            return jsonify({
                'success': False,
                'error': 'Invalid numerical value',
                'message': str(e)
            }), 400
        
        # ============================================
        # 5. CREATE INTERACTION FEATURE
        # ============================================
        # Interaction feature: RoomType_Encoded × Review_Scores_Rating
        interaction_feature = room_type_encoded * review_scores_rating
        logger.info(f"Interaction feature created: {interaction_feature}")
        
        # ============================================
        # 6. CREATE FEATURE ARRAY FOR MODEL
        # ============================================
        # IMPORTANT: Features MUST be in the SAME ORDER as training data
        # Order: beds, review_scores_rating, number_of_reviews, host_tenure_days,
        #        neighbourhood_encoded, room_type_encoded, property_type_encoded,
        #        review_bin_encoded, interaction_feature
        
        features_array = np.array([[
            beds,
            review_scores_rating,
            number_of_reviews,
            host_tenure_days,
            neighbourhood_encoded,
            room_type_encoded,
            property_type_encoded,
            review_bin_encoded,
            interaction_feature
        ]])
        
        logger.info(f"Features array shape: {features_array.shape}")
        logger.info(f"Features array: {features_array}")
        
        # ============================================
        # 7. MAKE PREDICTION
        # ============================================
        predicted_price = model.predict(features_array)[0]
        logger.info(f"Predicted price: ${predicted_price:.2f}")
        
        # ============================================
        # 8. DETERMINE CONFIDENCE LEVEL
        # ============================================
        confidence = "High"
        if review_scores_rating < 4.0:
            confidence = "Medium"
        if number_of_reviews < 5:
            confidence = "Medium"
        if number_of_reviews == 0:
            confidence = "Low"
        
        logger.info(f"Confidence level: {confidence}")
        
        # ============================================
        # 9. PREPARE RESPONSE
        # ============================================
        response = {
            'success': True,
            'predicted_price': round(predicted_price, 2),
            'currency': 'USD',
            'confidence': confidence,
            'input_features': {
                'neighbourhood': data['neighbourhood'],
                'room_type': data['room_type'],
                'property_type': data['property_type'],
                'beds': beds,
                'review_scores_rating': review_scores_rating,
                'number_of_reviews': number_of_reviews,
                'host_tenure_days': host_tenure_days,
                'interaction_feature': round(interaction_feature, 2)
            },
            'model_info': {
                'algorithm': 'Random Forest Regressor',
                'n_estimators': model.n_estimators,
                'max_depth': model.max_depth
            },
            'message': 'Prediction successful'
        }
        
        logger.info("Response prepared successfully")
        return jsonify(response), 200
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Prediction failed',
            'message': str(e)
        }), 500

# ============================================
# ERROR HANDLERS
# ============================================
@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'error': 'Not Found',
        'message': 'The requested endpoint does not exist',
        'available_endpoints': ['/', '/health', '/predict']
    }), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({
        'error': 'Internal Server Error',
        'message': 'An unexpected error occurred'
    }), 500

# ============================================
# RUN APPLICATION
# ============================================
if __name__ == '__main__':
    print("\n" + "=" * 80)
    print("AIRBNB PRICE PREDICTION API - FLASK APPLICATION")
    print("=" * 80)
    print("\n✓ Flask app starting...")
    print("✓ Model loaded and ready for predictions")
    print("\nAvailable endpoints:")
    print("  GET  /       - API information")
    print("  GET  /health - Health check")
    print("  POST /predict - Price prediction")
    print("\nServer running at: http://127.0.0.1:5000")
    print("\nExample prediction request:")
    print("""
curl -X POST http://127.0.0.1:5000/predict \\
  -H "Content-Type: application/json" \\
  -d '{
    "neighbourhood": "Brooklyn",
    "room_type": "Entire home/apt",
    "property_type": "Apartment",
    "beds": 2,
    "review_scores_rating": 4.8,
    "review_scores_rating_bin": "4.5-5.0",
    "number_of_reviews": 50,
    "host_tenure_days": 1500
  }'
    """)
    print("=" * 80 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000)