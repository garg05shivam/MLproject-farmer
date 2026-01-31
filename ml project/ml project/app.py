from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import pandas as pd
import numpy as np
import joblib
import logging
from datetime import datetime
import os
import pickle
import random
from werkzeug.utils import secure_filename

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Crop database with optimal growing conditions
CROPS_DB = {
    'wheat': {
        'name': 'Wheat',
        'temp_range': {'min': 15, 'optimal': 25, 'max': 30},
        'humidity_range': {'min': 45, 'optimal': 60, 'max': 70},
        'soil_moisture_range': {'min': 55, 'optimal': 65, 'max': 75},
        'growth_stages': {
            'germination': {'days': '7-10', 'temp': '20-25'},
            'tillering': {'days': '20-25', 'temp': '16-22'},
            'stem_elongation': {'days': '30-35', 'temp': '18-24'},
            'heading': {'days': '25-30', 'temp': '22-28'},
            'ripening': {'days': '30-35', 'temp': '24-30'}
        },
        'water_requirement_mm_per_season': 450
    },
    'rice': {
        'name': 'Rice',
        'temp_range': {'min': 20, 'optimal': 30, 'max': 35},
        'humidity_range': {'min': 60, 'optimal': 80, 'max': 90},
        'soil_moisture_range': {'min': 80, 'optimal': 90, 'max': 100},
        'growth_stages': {
            'germination': {'days': '5-7', 'temp': '25-30'},
            'seedling': {'days': '15-20', 'temp': '28-32'},
            'tillering': {'days': '25-30', 'temp': '28-32'},
            'panicle_initiation': {'days': '30-35', 'temp': '28-32'},
            'flowering': {'days': '30-35', 'temp': '28-32'}
        },
        'water_requirement_mm_per_season': 1200
    },
    'maize': {
        'name': 'Maize (Corn)',
        'temp_range': {'min': 18, 'optimal': 28, 'max': 35},
        'humidity_range': {'min': 50, 'optimal': 65, 'max': 80},
        'soil_moisture_range': {'min': 60, 'optimal': 70, 'max': 80},
        'growth_stages': {
            'germination': {'days': '5-7', 'temp': '20-25'},
            'vegetative': {'days': '25-30', 'temp': '24-30'},
            'tasseling': {'days': '15-20', 'temp': '26-32'},
            'silking': {'days': '10-15', 'temp': '26-32'},
            'maturity': {'days': '35-45', 'temp': '24-30'}
        },
        'water_requirement_mm_per_season': 600
    },
    'cotton': {
        'name': 'Cotton',
        'temp_range': {'min': 20, 'optimal': 30, 'max': 35},
        'humidity_range': {'min': 40, 'optimal': 60, 'max': 70},
        'soil_moisture_range': {'min': 50, 'optimal': 65, 'max': 75},
        'growth_stages': {
            'germination': {'days': '5-7', 'temp': '25-30'},
            'seedling': {'days': '20-25', 'temp': '25-30'},
            'flowering': {'days': '25-30', 'temp': '28-32'},
            'boll_development': {'days': '40-45', 'temp': '25-30'},
            'maturity': {'days': '25-30', 'temp': '25-30'}
        },
        'water_requirement_mm_per_season': 700
    },
    'sugarcane': {
        'name': 'Sugarcane',
        'temp_range': {'min': 22, 'optimal': 30, 'max': 38},
        'humidity_range': {'min': 55, 'optimal': 75, 'max': 85},
        'soil_moisture_range': {'min': 65, 'optimal': 80, 'max': 90},
        'growth_stages': {
            'germination': {'days': '7-10', 'temp': '25-32'},
            'tillering': {'days': '30-40', 'temp': '28-35'},
            'grand_growth': {'days': '120-150', 'temp': '28-35'},
            'maturity': {'days': '45-60', 'temp': '25-30'},
            'ripening': {'days': '30-45', 'temp': '20-25'}
        },
        'water_requirement_mm_per_season': 1500
    }
}

def get_crop_recommendation(temperature, humidity, soil_moisture, crop_type):
    """Get crop-specific recommendations based on current conditions"""
    if crop_type not in CROPS_DB:
        return {'error': 'Crop type not found in database'}
    
    crop = CROPS_DB[crop_type]
    recommendations = {
        'crop_name': crop['name'],
        'status': 'optimal',
        'warnings': [],
        'suggestions': []
    }
    
    # Check temperature conditions
    if temperature < crop['temp_range']['min']:
        recommendations['status'] = 'warning'
        recommendations['warnings'].append(f"Temperature too low for {crop['name']}")
        recommendations['suggestions'].append("Consider using cold protection methods or wait for warmer conditions")
    elif temperature > crop['temp_range']['max']:
        recommendations['status'] = 'warning'
        recommendations['warnings'].append(f"Temperature too high for {crop['name']}")
        recommendations['suggestions'].append("Consider shade protection or irrigation to cool the crop")
    
    # Check humidity conditions
    if humidity < crop['humidity_range']['min']:
        recommendations['warnings'].append(f"Humidity too low for {crop['name']}")
        recommendations['suggestions'].append("Consider using irrigation or humidity management techniques")
    elif humidity > crop['humidity_range']['max']:
        recommendations['warnings'].append(f"Humidity too high for {crop['name']}")
        recommendations['suggestions'].append("Improve ventilation to reduce humidity")
    
    # Check soil moisture conditions
    if soil_moisture < crop['soil_moisture_range']['min']:
        recommendations['warnings'].append(f"Soil moisture too low for {crop['name']}")
        recommendations['suggestions'].append("Increase irrigation frequency")
    elif soil_moisture > crop['soil_moisture_range']['max']:
        recommendations['warnings'].append(f"Soil moisture too high for {crop['name']}")
        recommendations['suggestions'].append("Reduce irrigation and improve drainage")
    
    # Add water requirement information
    recommendations['water_info'] = {
        'total_season_requirement': crop['water_requirement_mm_per_season'],
        'approximate_daily_requirement': round(crop['water_requirement_mm_per_season'] / 120, 2)  # Assuming 120 day season
    }
    
    return recommendations

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Change this to a secure secret key

# Hardcoded user credentials (in a real application, use a database)
USERS = {
    'admin': 'admin123',
    'farmer': 'farmer123'
}

# Load the trained model, scaler, and feature names
try:
    # Get the directory where app.py is located
    app_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Construct paths relative to app.py location
    model_path = os.path.join(app_dir, 'model.pkl')
    scaler_path = os.path.join(app_dir, 'scaler.pkl')
    feature_names_path = os.path.join(app_dir, 'feature_names.pkl')
    
    logger.info(f"Loading model from: {model_path}")
    logger.info(f"Loading scaler from: {scaler_path}")
    logger.info(f"Loading feature names from: {feature_names_path}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
    if not os.path.exists(feature_names_path):
        raise FileNotFoundError(f"Feature names file not found: {feature_names_path}")
    
    # Check file permissions
    if not os.access(model_path, os.R_OK):
        raise PermissionError(f"No read permission for model file: {model_path}")
    if not os.access(scaler_path, os.R_OK):
        raise PermissionError(f"No read permission for scaler file: {scaler_path}")
    if not os.access(feature_names_path, os.R_OK):
        raise PermissionError(f"No read permission for feature names file: {feature_names_path}")
    
    # Load files with explicit error handling
    try:
        model = joblib.load(model_path)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise
    
    try:
        scaler = joblib.load(scaler_path)
        logger.info("Scaler loaded successfully")
    except Exception as e:
        logger.error(f"Error loading scaler: {str(e)}")
        raise
    
    try:
        feature_names = joblib.load(feature_names_path)
        logger.info("Feature names loaded successfully")
    except Exception as e:
        logger.error(f"Error loading feature names: {str(e)}")
        raise
        
except FileNotFoundError as e:
    logger.error(f"Missing required file: {str(e)}")
    raise
except PermissionError as e:
    logger.error(f"Permission error: {str(e)}")
    raise
except Exception as e:
    logger.error(f"Error loading model files: {str(e)}")
    raise

def create_advanced_features(data):
    """Create advanced features from input data"""
    # Calculate heat index
    data['heat_index'] = 0.5 * (data['temperature'] + 61.0 + ((data['temperature'] - 68.0) * 1.2) + (data['humidity'] * 0.094))
    
    # Calculate evapotranspiration (simplified)
    data['evapotranspiration'] = 0.0023 * (data['temperature'] + 17.8) * np.sqrt(data['temperature'] + 273.2) * (1 - data['humidity']/100)
    
    # Calculate moisture deficit
    data['moisture_deficit'] = 100 - data['soil_moisture']
    
    # Calculate rainfall effect
    data['rainfall_effect'] = data['rainfall'] * (1 - data['humidity']/100)
    
    # Calculate soil health (simplified)
    data['soil_health'] = (data['organic_matter'] * 0.7 + data['soil_moisture'] * 0.3) / 100
    
    # Calculate water holding capacity (simplified)
    data['water_holding_capacity'] = (data['organic_matter'] * 0.5 + data['soil_moisture'] * 0.5) / 100
    
    # Calculate irrigation need index
    data['irrigation_need_index'] = (
        (data['temperature'] * 0.3) +
        (data['moisture_deficit'] * 0.3) +
        (data['evapotranspiration'] * 0.2) +
        ((100 - data['humidity']) * 0.2)
    ) / 100
    
    return data

def calculate_irrigation_recommendations(data):
    """Calculate detailed irrigation recommendations"""
    # Get crop-specific water requirements
    crop_type = data['crop_type'].iloc[0] if isinstance(data, pd.DataFrame) else data['crop_type']
    crop_type = crop_type.lower()
    
    if crop_type in CROPS_DB:
        base_water_requirement = CROPS_DB[crop_type]['water_requirement_mm_per_season'] / 120  # Daily requirement
    else:
        base_water_requirement = 5.0  # Default daily requirement in mm

    # Calculate moisture deficit
    moisture_deficit = 100 - (data['soil_moisture'].iloc[0] if isinstance(data, pd.DataFrame) else data['soil_moisture'])
    
    # Calculate temperature factor (higher temperature = more water needed)
    temp_factor = 1.0
    temperature = data['temperature'].iloc[0] if isinstance(data, pd.DataFrame) else data['temperature']
    humidity = data['humidity'].iloc[0] if isinstance(data, pd.DataFrame) else data['humidity']
    
    if temperature > 30:
        temp_factor = 1.5
    elif temperature > 25:
        temp_factor = 1.2
    elif temperature < 15:
        temp_factor = 0.8
    
    # Calculate humidity factor (lower humidity = more water needed)
    humidity_factor = 1.0
    if humidity < 40:
        humidity_factor = 1.3
    elif humidity < 60:
        humidity_factor = 1.1
    elif humidity > 80:
        humidity_factor = 0.9
    
    # Calculate final water requirement
    water_requirement = base_water_requirement * temp_factor * humidity_factor * (moisture_deficit / 100)
    
    # Calculate duration based on water requirement and soil type
    # Assuming application rate of 2mm per hour
    duration = int(water_requirement * 30)  # 30 minutes per mm
    
    # Determine best time based on current conditions
    current_hour = datetime.now().hour
    if 5 <= current_hour < 10:
        best_time = "Early Morning (5 AM - 10 AM)"
    elif 16 <= current_hour < 20:
        best_time = "Late Afternoon (4 PM - 8 PM)"
    else:
        best_time = "Early Morning (Recommended)"
    
    # Calculate estimated cost (per hectare)
    # Assuming $0.1 per mm of water
    estimated_cost = water_requirement * 0.1
    
    # Add recommendations based on conditions
    recommendations = []
    if moisture_deficit > 50:
        recommendations.append("Urgent: Soil moisture is very low")
    elif moisture_deficit > 30:
        recommendations.append("Moderate: Soil moisture is below optimal")
    
    if temperature > 30:
        recommendations.append("High temperature: Consider additional irrigation")
    if humidity < 40:
        recommendations.append("Low humidity: Increase irrigation frequency")
    
    return {
        'water_requirement': round(water_requirement, 2),
        'duration': duration,
        'best_time': best_time,
        'estimated_cost': round(estimated_cost, 2),
        'recommendations': recommendations,
        'factors': {
            'temperature_factor': round(temp_factor, 2),
            'humidity_factor': round(humidity_factor, 2),
            'moisture_deficit': round(moisture_deficit, 2)
        }
    }

@app.route('/')
def index():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username in USERS and USERS[username] == password:
            session['username'] = username
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error='Invalid username or password')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

def calculate_rainfall(temperature, humidity):
    """
    Calculate estimated rainfall in mm based on temperature and humidity.
    This is a simplified model that estimates rainfall based on environmental conditions.
    
    Parameters:
    - temperature: Temperature in Celsius
    - humidity: Humidity percentage (0-100)
    
    Returns:
    - Estimated rainfall in millimeters
    """
    # Simple formula: rainfall increases with humidity and moderate temperatures
    # Base calculation: humidity * 0.2 gives a base rainfall value
    base_rainfall = humidity * 0.2
    
    # Temperature adjustment factor
    # Optimal temperature range for rainfall is 15-25°C
    if 15 <= temperature <= 25:
        temp_factor = 1.5  # Optimal temperature range
    elif 10 <= temperature < 15 or 25 < temperature <= 30:
        temp_factor = 1.0  # Acceptable temperature range
    else:
        temp_factor = 0.5  # Less favorable temperature range
    
    # Calculate final rainfall
    rainfall = base_rainfall * temp_factor
    
    # Add a small random factor to make it more realistic
    rainfall = rainfall * random.uniform(0.9, 1.1)
    
    # Round to 2 decimal places
    rainfall = round(rainfall, 2)
    
    # Log the calculation
    logger.info(f"Rainfall calculation: temp={temperature}, humidity={humidity}, result={rainfall}mm")
    
    return rainfall

@app.route('/predict', methods=['POST'])
def predict():
    if 'username' not in session:
        return jsonify({'error': 'Please log in first'}), 401

    try:
        # Check if request has JSON data
        if not request.is_json:
            return jsonify({'error': 'Request must contain JSON data'}), 400
            
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided in request'}), 400
            
        app.logger.info(f"Received data: {data}")
        
        # Validate required fields with detailed error messages
        required_fields = ['temperature', 'humidity', 'soil_moisture', 'wind_speed', 'organic_matter', 'crop_type', 'days_since_planting']
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            error_msg = f'Missing required fields: {", ".join(missing_fields)}'
            app.logger.error(error_msg)
            return jsonify({'error': error_msg}), 400

        # Get and validate crop type
        crop_type = data.get('crop_type', '').lower()
        if not crop_type:
            return jsonify({'error': 'Crop type is required'}), 400
        if crop_type not in CROPS_DB:
            available_crops = ", ".join(CROPS_DB.keys())
            return jsonify({'error': f'Invalid crop type. Available crops: {available_crops}'}), 400

        # Convert and validate numeric values with detailed error messages
        try:
            input_data = {
                'temperature': float(data['temperature']),
                'humidity': float(data['humidity']),
                'soil_moisture': float(data['soil_moisture']),
                'wind_speed': float(data['wind_speed']),
                'organic_matter': float(data['organic_matter']),
                'days_since_planting': int(data['days_since_planting']),
                'crop_type': crop_type
            }
        except (ValueError, TypeError) as e:
            app.logger.error(f"Value conversion error: {str(e)}")
            return jsonify({'error': 'All numeric fields must contain valid numbers'}), 400

        # Calculate rainfall
        try:
            input_data['rainfall'] = calculate_rainfall(input_data['temperature'], input_data['humidity'])
            app.logger.info(f"Calculated rainfall: {input_data['rainfall']} mm")
        except Exception as e:
            app.logger.error(f"Rainfall calculation error: {str(e)}")
            return jsonify({'error': 'Error calculating rainfall'}), 400

        # Validate ranges with detailed error messages
        validation_errors = []
        if not (-50 <= input_data['temperature'] <= 50):
            validation_errors.append('Temperature must be between -50°C and 50°C')
        if not (0 <= input_data['humidity'] <= 100):
            validation_errors.append('Humidity must be between 0 and 100')
        if not (0 <= input_data['soil_moisture'] <= 100):
            validation_errors.append('Soil moisture must be between 0 and 100')
        if not (0 <= input_data['organic_matter'] <= 100):
            validation_errors.append('Organic matter must be between 0 and 100')
        if input_data['rainfall'] < 0:
            validation_errors.append('Rainfall cannot be negative')
        if input_data['wind_speed'] < 0:
            validation_errors.append('Wind speed cannot be negative')
        if input_data['days_since_planting'] < 0:
            validation_errors.append('Days since planting cannot be negative')

        if validation_errors:
            return jsonify({'error': 'Validation errors', 'details': validation_errors}), 400

        # Get crop-specific recommendations
        try:
            crop_recommendations = get_crop_recommendation(
                input_data['temperature'],
                input_data['humidity'],
                input_data['soil_moisture'],
                crop_type
            )
        except Exception as e:
            app.logger.error(f"Crop recommendations error: {str(e)}")
            return jsonify({'error': 'Error getting crop recommendations'}), 400

        # Create DataFrame with input data
        try:
            input_df = pd.DataFrame([input_data])
            input_df = create_advanced_features(input_df)
            app.logger.info("Advanced features created successfully")
        except Exception as e:
            app.logger.error(f"DataFrame creation error: {str(e)}")
            return jsonify({'error': 'Error processing input data'}), 400

        # Ensure the order of features matches the training data
        feature_order = [
            'temperature', 'humidity', 'rainfall', 'soil_moisture', 
            'wind_speed', 'organic_matter', 'heat_index', 'evapotranspiration',
            'rainfall_effect', 'soil_health', 'moisture_deficit',
            'water_holding_capacity', 'irrigation_need_index'
        ]
        
        # Reorder columns to match training data
        try:
            input_df = input_df[feature_order]
        except KeyError as e:
            app.logger.error(f"Missing feature: {str(e)}")
            return jsonify({'error': f'Missing required feature: {str(e)}'}), 400
        
        # Scale the input data
        try:
            input_scaled = scaler.transform(input_df)
            app.logger.info(f"Scaled input data shape: {input_scaled.shape}")
        except Exception as e:
            app.logger.error(f"Scaling error: {str(e)}")
            return jsonify({'error': 'Error scaling input data'}), 400

        # Make prediction
        try:
            model_prediction = model.predict(input_scaled)[0]
            model_probability = model.predict_proba(input_scaled)[0]
            irrigation_need = input_df['irrigation_need_index'].iloc[0]
            confidence_score = (model_probability[1] * 0.7 + irrigation_need * 0.3) * 100
            
            if model_prediction == 1 or (model_prediction == 0 and irrigation_need > 0.7):
                prediction = 1
            elif model_prediction == 0 and irrigation_need < 0.3:
                prediction = 0
            else:
                prediction = model_prediction
                
            app.logger.info(f"Prediction made: {prediction}, Confidence: {confidence_score:.2f}%")
        except Exception as e:
            app.logger.error(f"Prediction error: {str(e)}")
            return jsonify({'error': 'Error making prediction'}), 400

        # Get irrigation recommendations
        try:
            irrigation_df = input_df.copy()
            irrigation_df['crop_type'] = crop_type
            irrigation_recommendations = calculate_irrigation_recommendations(irrigation_df)
            
            if irrigation_need > 0.7 or model_probability[1] > 0.8:
                irrigation_recommendations['water_requirement'] *= 1.5
                irrigation_recommendations['duration'] = int(irrigation_recommendations['duration'] * 1.5)
            elif irrigation_need < 0.3 and model_probability[1] < 0.3:
                irrigation_recommendations['water_requirement'] *= 0.5
                irrigation_recommendations['duration'] = int(irrigation_recommendations['duration'] * 0.5)
                
            app.logger.info(f"Recommendations calculated successfully")
        except Exception as e:
            app.logger.error(f"Recommendations error: {str(e)}")
            return jsonify({'error': 'Error calculating recommendations'}), 400

        # Get growth stage recommendations
        try:
            growth_stage_info = get_growth_stage_recommendations(input_data, crop_type, input_data['days_since_planting'])
        except Exception as e:
            app.logger.error(f"Growth stage error: {str(e)}")
            growth_stage_info = None

        # Prepare response
        result = {
            'prediction': "Irrigation Required" if prediction == 1 else "No Irrigation Needed",
            'confidence': round(confidence_score, 2),
            'irrigation_recommendations': irrigation_recommendations,
            'crop_recommendations': crop_recommendations,
            'growth_stage_info': growth_stage_info,
            'advanced_features': input_df.to_dict('records')[0],
            'crop_info': CROPS_DB[crop_type],
            'prediction_details': {
                'model_prediction': "Irrigation Required" if model_prediction == 1 else "No Irrigation Needed",
                'model_confidence': round(model_probability[1] * 100, 2),
                'irrigation_need_index': round(irrigation_need * 100, 2)
            }
        }

        app.logger.info(f"Successfully processed prediction request")
        return jsonify(result)

    except Exception as e:
        app.logger.error(f"Unexpected error: {str(e)}")
        return jsonify({'error': 'An unexpected error occurred', 'details': str(e)}), 500

# Add new crop health monitoring functions
def analyze_crop_health(data):
    """Analyze crop health based on various parameters"""
    health_score = 0
    warnings = []
    recommendations = []
    
    # Temperature impact on health
    if data['temperature'] < 15:
        health_score -= 20
        warnings.append("Low temperature may affect crop growth")
        recommendations.append("Consider using protective covers")
    elif data['temperature'] > 35:
        health_score -= 20
        warnings.append("High temperature may stress the crop")
        recommendations.append("Increase irrigation frequency")
    
    # Soil moisture impact
    if data['soil_moisture'] < 50:
        health_score -= 15
        warnings.append("Low soil moisture may affect crop health")
        recommendations.append("Increase irrigation")
    elif data['soil_moisture'] > 90:
        health_score -= 15
        warnings.append("Excessive soil moisture may cause root problems")
        recommendations.append("Improve drainage")
    
    # Humidity impact
    if data['humidity'] < 40:
        health_score -= 10
        warnings.append("Low humidity may cause moisture stress")
        recommendations.append("Consider misting or increased irrigation")
    elif data['humidity'] > 90:
        health_score -= 10
        warnings.append("High humidity may promote disease")
        recommendations.append("Improve ventilation")
    
    # Calculate final health score (0-100)
    health_score = max(0, min(100, 70 + health_score))
    
    # Determine health status
    if health_score >= 80:
        status = "Excellent"
    elif health_score >= 60:
        status = "Good"
    elif health_score >= 40:
        status = "Fair"
    else:
        status = "Poor"
    
    return {
        'health_score': health_score,
        'status': status,
        'warnings': warnings,
        'recommendations': recommendations
    }

def predict_disease_risk(data):
    """Predict disease risk based on environmental conditions"""
    risk_score = 0
    potential_diseases = []
    
    # High humidity and temperature increase disease risk
    if data['humidity'] > 80 and data['temperature'] > 25:
        risk_score += 30
        potential_diseases.append("Fungal diseases")
    
    # Low temperature and high humidity
    if data['temperature'] < 15 and data['humidity'] > 70:
        risk_score += 20
        potential_diseases.append("Bacterial diseases")
    
    # Excessive soil moisture
    if data['soil_moisture'] > 85:
        risk_score += 25
        potential_diseases.append("Root rot diseases")
    
    # Calculate final risk score (0-100)
    risk_score = min(100, risk_score)
    
    # Determine risk level
    if risk_score >= 70:
        risk_level = "High"
    elif risk_score >= 40:
        risk_level = "Medium"
    else:
        risk_level = "Low"
    
    return {
        'risk_score': risk_score,
        'risk_level': risk_level,
        'potential_diseases': potential_diseases
    }

def predict_pest_risk(data):
    """Predict pest infestation risk based on environmental conditions"""
    risk_score = 0
    potential_pests = []
    
    # Warm and humid conditions favor many pests
    if data['temperature'] > 25 and data['humidity'] > 70:
        risk_score += 30
        potential_pests.append("Aphids")
        potential_pests.append("Whiteflies")
    
    # Dry conditions favor some pests
    if data['humidity'] < 40 and data['temperature'] > 20:
        risk_score += 20
        potential_pests.append("Spider mites")
    
    # Calculate final risk score (0-100)
    risk_score = min(100, risk_score)
    
    # Determine risk level
    if risk_score >= 60:
        risk_level = "High"
    elif risk_score >= 30:
        risk_level = "Medium"
    else:
        risk_level = "Low"
    
    return {
        'risk_score': risk_score,
        'risk_level': risk_level,
        'potential_pests': potential_pests
    }

def monitor_growth_rate(data, crop_type):
    """Monitor and predict crop growth rate"""
    if crop_type not in CROPS_DB:
        return {'error': 'Crop type not found in database'}
    
    crop = CROPS_DB[crop_type]
    growth_rate = 0
    
    # Temperature impact on growth
    if crop['temp_range']['min'] <= data['temperature'] <= crop['temp_range']['max']:
        growth_rate += 30
    else:
        growth_rate -= 20
    
    # Soil moisture impact
    if crop['soil_moisture_range']['min'] <= data['soil_moisture'] <= crop['soil_moisture_range']['max']:
        growth_rate += 30
    else:
        growth_rate -= 20
    
    # Humidity impact
    if crop['humidity_range']['min'] <= data['humidity'] <= crop['humidity_range']['max']:
        growth_rate += 20
    else:
        growth_rate -= 15
    
    # Calculate final growth rate (0-100)
    growth_rate = max(0, min(100, 50 + growth_rate))
    
    return {
        'growth_rate': growth_rate,
        'optimal_conditions': {
            'temperature': crop['temp_range'],
            'humidity': crop['humidity_range'],
            'soil_moisture': crop['soil_moisture_range']
        }
    }

# Add new route for crop health monitoring
@app.route('/crop-health', methods=['POST'])
def crop_health():
    if 'username' not in session:
        return jsonify({'error': 'Please log in first'}), 401

    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['temperature', 'humidity', 'soil_moisture', 'crop_type']
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({'error': f'Missing required fields: {", ".join(missing_fields)}'}), 400

        # Convert and validate values
        input_data = {
            'temperature': float(data['temperature']),
            'humidity': float(data['humidity']),
            'soil_moisture': float(data['soil_moisture']),
            'crop_type': data['crop_type']
        }
        
        # Always calculate rainfall automatically based on temperature and humidity
        input_data['rainfall'] = calculate_rainfall(input_data['temperature'], input_data['humidity'])
        logger.info(f"Calculated rainfall: {input_data['rainfall']} mm")

        # Get all health-related analyses
        health_analysis = analyze_crop_health(input_data)
        disease_risk = predict_disease_risk(input_data)
        pest_risk = predict_pest_risk(input_data)
        growth_rate = monitor_growth_rate(input_data, input_data['crop_type'])

        return jsonify({
            'health_analysis': health_analysis,
            'disease_risk': disease_risk,
            'pest_risk': pest_risk,
            'growth_rate': growth_rate,
            'calculated_rainfall': input_data['rainfall']
        })

    except Exception as e:
        logger.error(f"Error in crop health analysis: {str(e)}")
        return jsonify({'error': str(e)}), 500

def calculate_current_growth_stage(crop_type, days_since_planting):
    """Calculate the current growth stage based on days since planting"""
    if crop_type not in CROPS_DB:
        return {'error': 'Crop type not found in database'}
    
    crop = CROPS_DB[crop_type]
    stages = crop['growth_stages']
    
    # Convert days ranges to numbers for comparison
    stage_days = {}
    current_stage = None
    next_stage = None
    days_in_current_stage = 0
    total_days_for_stage = 0
    
    for stage, info in stages.items():
        days_range = [int(x) for x in info['days'].split('-')]
        stage_days[stage] = {
            'start': days_range[0],
            'end': days_range[1],
            'temp_range': info['temp']
        }
    
    # Sort stages by start day
    sorted_stages = sorted(stage_days.items(), key=lambda x: x[1]['start'])
    
    # Find current stage
    for i, (stage, info) in enumerate(sorted_stages):
        if days_since_planting >= info['start'] and days_since_planting <= info['end']:
            current_stage = stage
            days_in_current_stage = days_since_planting - info['start']
            total_days_for_stage = info['end'] - info['start']
            if i < len(sorted_stages) - 1:
                next_stage = sorted_stages[i + 1][0]
            break
        elif days_since_planting < info['start']:
            if i == 0:
                current_stage = stage
                days_in_current_stage = days_since_planting
                total_days_for_stage = info['start']
            else:
                current_stage = sorted_stages[i - 1][0]
                next_stage = stage
                days_in_current_stage = days_since_planting - sorted_stages[i - 1][1]['end']
                total_days_for_stage = info['start'] - sorted_stages[i - 1][1]['end']
            break
    
    if not current_stage:
        current_stage = sorted_stages[-1][0]
        next_stage = None
        days_in_current_stage = days_since_planting - sorted_stages[-1][1]['end']
        total_days_for_stage = 0
    
    # Calculate progress percentage
    progress = min(100, (days_in_current_stage / total_days_for_stage * 100) if total_days_for_stage > 0 else 100)
    
    return {
        'current_stage': current_stage,
        'next_stage': next_stage,
        'days_in_current_stage': days_in_current_stage,
        'total_days_for_stage': total_days_for_stage,
        'progress': progress,
        'stage_info': stage_days[current_stage]
    }

def get_growth_stage_recommendations(data, crop_type, days_since_planting=None):
    """Get detailed recommendations based on crop growth stage"""
    if crop_type not in CROPS_DB:
        return {'error': 'Crop type not found in database'}
    
    crop = CROPS_DB[crop_type]
    recommendations = []
    stage_info = {}
    
    # Get current growth stage if days_since_planting is provided
    if days_since_planting is not None:
        stage_info = calculate_current_growth_stage(crop_type, days_since_planting)
        current_stage = stage_info['current_stage']
    else:
        current_stage = None
    
    # Get stage-specific recommendations
    for stage, info in crop['growth_stages'].items():
        temp_range = [int(x) for x in info['temp'].split('-')]
        stage_rec = {
            'stage': stage.replace('_', ' ').title(),
            'optimal_temp': info['temp'],
            'days_range': info['days'],
            'current_temp': data['temperature'],
            'recommendations': []
        }
        
        # Temperature recommendations
        if data['temperature'] < temp_range[0]:
            stage_rec['recommendations'].append({
                'type': 'temperature',
                'message': f'Temperature is too low for {stage} stage',
                'action': 'Consider using protective covers or heating systems',
                'priority': 'high'
            })
        elif data['temperature'] > temp_range[1]:
            stage_rec['recommendations'].append({
                'type': 'temperature',
                'message': f'Temperature is too high for {stage} stage',
                'action': 'Implement cooling measures or shade protection',
                'priority': 'high'
            })
        
        # Stage-specific recommendations
        if stage == 'germination':
            if data['soil_moisture'] < 60:
                stage_rec['recommendations'].append({
                    'type': 'moisture',
                    'message': 'Soil moisture is critical during germination',
                    'action': 'Maintain consistent soil moisture through regular irrigation',
                    'priority': 'high'
                })
        elif stage == 'flowering':
            if data['humidity'] > 80:
                stage_rec['recommendations'].append({
                    'type': 'humidity',
                    'message': 'High humidity during flowering can affect pollination',
                    'action': 'Improve ventilation to reduce humidity',
                    'priority': 'medium'
                })
        
        recommendations.append(stage_rec)
    
    return {
        'current_stage_info': stage_info,
        'stage_recommendations': recommendations
    }

@app.route('/crop-health-page', methods=['GET'])
def crop_health_page():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    # Get query parameters
    temperature = request.args.get('temperature', type=float)
    humidity = request.args.get('humidity', type=float)
    soil_moisture = request.args.get('soil_moisture', type=float)
    crop_type = request.args.get('crop_type')
    
    if not all([temperature, humidity, soil_moisture, crop_type]):
        return render_template('crop_health.html', error="Missing required parameters")
    
    # Prepare input data
    input_data = {
        'temperature': temperature,
        'humidity': humidity,
        'soil_moisture': soil_moisture,
        'crop_type': crop_type
    }
    
    # Always calculate rainfall automatically
    input_data['rainfall'] = calculate_rainfall(temperature, humidity)
    logger.info(f"Calculated rainfall: {input_data['rainfall']} mm")
    
    # Get all health-related analyses
    health_analysis = analyze_crop_health(input_data)
    disease_risk = predict_disease_risk(input_data)
    pest_risk = predict_pest_risk(input_data)
    growth_rate = monitor_growth_rate(input_data, crop_type)
    interactive_recs = get_interactive_recommendations(input_data, crop_type)
    growth_stage_recs = get_growth_stage_recommendations(input_data, crop_type)
    
    return render_template('crop_health.html',
                         temperature=temperature,
                         humidity=humidity,
                         soil_moisture=soil_moisture,
                         rainfall=input_data['rainfall'],
                         crop_type=crop_type,
                         health_analysis=health_analysis,
                         disease_risk=disease_risk,
                         pest_risk=pest_risk,
                         growth_rate=growth_rate,
                         interactive_recs=interactive_recs,
                         growth_stage_recs=growth_stage_recs)

def get_interactive_recommendations(data, crop_type):
    """Generate interactive recommendations based on current conditions"""
    recommendations = []
    alerts = []
    
    # Temperature-based recommendations
    if data['temperature'] < CROPS_DB[crop_type]['temp_range']['min']:
        recommendations.append({
            'type': 'temperature',
            'priority': 'high',
            'message': 'Temperature is below optimal range',
            'action': 'Consider using protective covers or heating systems',
            'icon': 'thermometer-low'
        })
    elif data['temperature'] > CROPS_DB[crop_type]['temp_range']['max']:
        recommendations.append({
            'type': 'temperature',
            'priority': 'high',
            'message': 'Temperature is above optimal range',
            'action': 'Implement cooling measures or shade protection',
            'icon': 'thermometer-high'
        })
    
    # Humidity-based recommendations
    if data['humidity'] < CROPS_DB[crop_type]['humidity_range']['min']:
        recommendations.append({
            'type': 'humidity',
            'priority': 'medium',
            'message': 'Low humidity detected',
            'action': 'Consider misting or increasing irrigation frequency',
            'icon': 'droplet'
        })
    elif data['humidity'] > CROPS_DB[crop_type]['humidity_range']['max']:
        recommendations.append({
            'type': 'humidity',
            'priority': 'medium',
            'message': 'High humidity detected',
            'action': 'Improve ventilation to reduce humidity',
            'icon': 'wind'
        })
    
    # Soil moisture-based recommendations
    if data['soil_moisture'] < CROPS_DB[crop_type]['soil_moisture_range']['min']:
        recommendations.append({
            'type': 'soil',
            'priority': 'high',
            'message': 'Low soil moisture detected',
            'action': 'Increase irrigation immediately',
            'icon': 'water'
        })
    elif data['soil_moisture'] > CROPS_DB[crop_type]['soil_moisture_range']['max']:
        recommendations.append({
            'type': 'soil',
            'priority': 'high',
            'message': 'Excessive soil moisture detected',
            'action': 'Reduce irrigation and improve drainage',
            'icon': 'water'
        })
    
    # Generate alerts based on multiple factors
    if (data['temperature'] > 30 and data['humidity'] > 80) or \
       (data['temperature'] < 10 and data['humidity'] < 40):
        alerts.append({
            'type': 'extreme_conditions',
            'message': 'Extreme environmental conditions detected',
            'severity': 'high',
            'action': 'Take immediate protective measures'
        })
    
    return {
        'recommendations': recommendations,
        'alerts': alerts
    }

@app.route('/calculate-rainfall', methods=['GET'])
def calculate_rainfall_route():
    """Route to test the rainfall calculation directly"""
    try:
        # Get parameters from query string
        temperature = request.args.get('temperature', type=float)
        humidity = request.args.get('humidity', type=float)
        
        # Validate parameters
        if temperature is None or humidity is None:
            return jsonify({
                'error': 'Missing parameters',
                'usage': '/calculate-rainfall?temperature=25&humidity=70'
            }), 400
        
        # Validate ranges
        if not (-50 <= temperature <= 50):
            return jsonify({'error': 'Temperature must be between -50°C and 50°C'}), 400
        if not (0 <= humidity <= 100):
            return jsonify({'error': 'Humidity must be between 0 and 100'}), 400
        
        # Calculate rainfall
        rainfall = calculate_rainfall(temperature, humidity)
        
        # Return result
        return jsonify({
            'temperature': temperature,
            'humidity': humidity,
            'rainfall_mm': rainfall,
            'message': f'Estimated rainfall: {rainfall} mm'
        })
        
    except Exception as e:
        logger.error(f"Error calculating rainfall: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/rainfall-calculator', methods=['GET'])
def rainfall_calculator_page():
    """Render the rainfall calculator page"""
    return render_template('rainfall_calculator.html')

# Configure upload folder
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Create uploads directory if it doesn't exist
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Plant disease database
PLANT_DISEASES = {
    'leaf_blight': {
        'name': 'Leaf Blight',
        'description': 'A fungal disease that causes brown spots on leaves, eventually leading to leaf death.',
        'treatments': [
            'Remove and destroy infected leaves',
            'Apply fungicide treatment',
            'Improve air circulation around plants',
            'Avoid overhead watering'
        ]
    },
    'powdery_mildew': {
        'name': 'Powdery Mildew',
        'description': 'A fungal disease that appears as white powdery spots on leaves and stems.',
        'treatments': [
            'Apply sulfur-based fungicide',
            'Remove infected plant parts',
            'Increase air circulation',
            'Reduce humidity around plants'
        ]
    },
    'root_rot': {
        'name': 'Root Rot',
        'description': 'A disease caused by fungi that attack the roots, leading to plant wilting and death.',
        'treatments': [
            'Improve soil drainage',
            'Reduce watering frequency',
            'Apply fungicide to soil',
            'Remove and replace infected soil'
        ]
    },
    'rust': {
        'name': 'Rust Disease',
        'description': 'A fungal disease that causes orange or brown pustules on leaves and stems.',
        'treatments': [
            'Remove infected leaves',
            'Apply fungicide treatment',
            'Improve air circulation',
            'Avoid overhead watering'
        ]
    }
}

def analyze_plant_image(image_path):
    """
    Analyze a plant image to detect diseases.
    This is a simplified version that randomly selects a disease or healthy status.
    In a real application, this would use a trained machine learning model.
    """
    # Simulate image analysis with random results
    # In a real application, this would use a trained model to analyze the image
    import random
    
    # 70% chance of being healthy, 30% chance of having a disease
    is_healthy = random.random() < 0.7
    
    if is_healthy:
        return {
            'is_healthy': True,
            'message': 'Plant appears to be healthy'
        }
    else:
        # Randomly select a disease
        disease_key = random.choice(list(PLANT_DISEASES.keys()))
        disease = PLANT_DISEASES[disease_key]
        
        return {
            'is_healthy': False,
            'disease_info': f"Detected {disease['name']}: {disease['description']}",
            'treatment': "Recommended treatments:\n" + "\n".join(f"- {t}" for t in disease['treatments'])
        }

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/analyze-plant', methods=['POST'])
def analyze_plant():
    if 'username' not in session:
        return jsonify({'error': 'Please log in first'}), 401
    
    # Check if the post request has the file part
    if 'photo' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['photo']
    
    # If user does not select file, browser also
    # submit an empty part without filename
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Create a secure filename with timestamp
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{timestamp}_{filename}"
            
            # Ensure uploads directory exists
            if not os.path.exists(app.config['UPLOAD_FOLDER']):
                os.makedirs(app.config['UPLOAD_FOLDER'])
                
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # Save the file
            file.save(filepath)
            
            # Log the file path for debugging
            logger.info(f"Saved file to: {filepath}")
            
            # Analyze the image
            try:
                analysis_result = analyze_plant_image(filepath)
                
                # Add the file cleanup in a try-except block
                try:
                    os.remove(filepath)
                    logger.info(f"Cleaned up file: {filepath}")
                except Exception as cleanup_error:
                    logger.error(f"Error cleaning up file {filepath}: {str(cleanup_error)}")
                
                return jsonify(analysis_result)
                
            except Exception as analysis_error:
                logger.error(f"Error analyzing image: {str(analysis_error)}")
                # Try to clean up the file even if analysis fails
                try:
                    os.remove(filepath)
                    logger.info(f"Cleaned up file after analysis error: {filepath}")
                except Exception as cleanup_error:
                    logger.error(f"Error cleaning up file {filepath}: {str(cleanup_error)}")
                return jsonify({'error': 'Failed to analyze image'}), 500
                
        except Exception as e:
            logger.error(f"Error processing uploaded file: {str(e)}")
            return jsonify({'error': 'Failed to process uploaded file'}), 500
            
    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    print("\n" + "="*50)
    print("FLASK APPLICATION STARTING")
    print("="*50)
    print("\nThe application is running at: http://127.0.0.1:5000")
    print("Open this URL in your web browser to access the application")
    print("\nPress CTRL+C to stop the server")
    print("="*50 + "\n")
    app.run(debug=True)