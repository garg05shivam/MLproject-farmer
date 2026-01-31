import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, mean_squared_error, r2_score
import joblib
import logging
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_and_clean_data(file_path):
    """Load and clean the dataset"""
    try:
        # Load the dataset
        df = pd.read_csv(file_path)
        logger.info(f"Loaded dataset with shape: {df.shape}")
        
        # Display basic information about the dataset
        logger.info("\nDataset Info:")
        logger.info(df.info())
        logger.info("\nMissing Values:")
        logger.info(df.isnull().sum())
        
        return df
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise

def handle_missing_values(df):
    """Handle missing values in the dataset"""
    try:
        # Create a copy of the dataframe
        df_cleaned = df.copy()
        
        # Separate numerical and categorical columns
        numerical_cols = df_cleaned.select_dtypes(include=['int64', 'float64']).columns
        categorical_cols = df_cleaned.select_dtypes(include=['object']).columns
        
        # Handle numerical missing values using median
        num_imputer = SimpleImputer(strategy='median')
        df_cleaned[numerical_cols] = num_imputer.fit_transform(df_cleaned[numerical_cols])
        
        # Handle categorical missing values using mode
        cat_imputer = SimpleImputer(strategy='most_frequent')
        df_cleaned[categorical_cols] = cat_imputer.fit_transform(df_cleaned[categorical_cols])
        
        logger.info("Missing values handled successfully")
        return df_cleaned
    except Exception as e:
        logger.error(f"Error handling missing values: {str(e)}")
        raise

def create_advanced_features(df):
    """Create advanced features from the dataset"""
    try:
        # Calculate heat index
        df['heat_index'] = 0.5 * (df['temperature'] + 61.0 + 
                                 ((df['temperature'] - 68.0) * 1.2) + 
                                 (df['humidity'] * 0.094))
        
        # Calculate evapotranspiration (simplified)
        df['evapotranspiration'] = 0.0023 * (df['temperature'] + 17.8) * \
                                 np.sqrt(df['temperature'] + 273.2) * \
                                 (1 - df['humidity']/100)
        
        # Calculate moisture deficit
        df['moisture_deficit'] = 100 - df['soil_moisture']
        
        # Calculate rainfall effect
        df['rainfall_effect'] = df['rainfall'] * (1 - df['humidity']/100)
        
        # Calculate soil health (simplified)
        df['soil_health'] = (df['organic_matter'] * 0.7 + df['soil_moisture'] * 0.3) / 100
        
        # Calculate water holding capacity (simplified)
        df['water_holding_capacity'] = (df['organic_matter'] * 0.5 + df['soil_moisture'] * 0.5) / 100
        
        # Calculate irrigation need index
        df['irrigation_need_index'] = (
            (df['temperature'] * 0.3) +
            (df['moisture_deficit'] * 0.3) +
            (df['evapotranspiration'] * 0.2) +
            ((100 - df['humidity']) * 0.2)
        ) / 100
        
        logger.info("Advanced features created successfully")
        return df
    except Exception as e:
        logger.error(f"Error creating advanced features: {str(e)}")
        raise

def prepare_data(df):
    """Prepare data for model training"""
    try:
        # Define features and target variables
        features = [
            'temperature', 'humidity', 'rainfall', 'soil_moisture',
            'wind_speed', 'organic_matter', 'heat_index', 'evapotranspiration',
            'rainfall_effect', 'soil_health', 'moisture_deficit',
            'water_holding_capacity', 'irrigation_need_index'
        ]
        
        # Classification target (irrigation needed or not)
        y_class = df['irrigation_needed']
        
        # Regression target (amount of water needed)
        y_reg = df['water_requirement']
        
        # Select features
        X = df[features]
        
        # Split the data
        X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = \
            train_test_split(X, y_class, y_reg, test_size=0.2, random_state=42)
        
        # Scale the features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        logger.info("Data prepared successfully for training")
        return X_train_scaled, X_test_scaled, y_class_train, y_class_test, \
               y_reg_train, y_reg_test, scaler, features
    except Exception as e:
        logger.error(f"Error preparing data: {str(e)}")
        raise

def train_models(X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test):
    """Train both classification and regression models"""
    try:
        # Train classification model
        clf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        clf_model.fit(X_train, y_class_train)
        
        # Train regression model
        reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
        reg_model.fit(X_train, y_reg_train)
        
        # Evaluate classification model
        y_class_pred = clf_model.predict(X_test)
        logger.info("\nClassification Report:")
        logger.info(classification_report(y_class_test, y_class_pred))
        
        # Evaluate regression model
        y_reg_pred = reg_model.predict(X_test)
        mse = mean_squared_error(y_reg_test, y_reg_pred)
        r2 = r2_score(y_reg_test, y_reg_pred)
        logger.info(f"\nRegression Metrics:")
        logger.info(f"Mean Squared Error: {mse:.2f}")
        logger.info(f"R2 Score: {r2:.2f}")
        
        return clf_model, reg_model
    except Exception as e:
        logger.error(f"Error training models: {str(e)}")
        raise

def save_models(clf_model, reg_model, scaler, feature_names):
    """Save the trained models and scaler"""
    try:
        # Create models directory if it doesn't exist
        if not os.path.exists('models'):
            os.makedirs('models')
        
        # Save models and scaler
        joblib.dump(clf_model, 'models/classification_model.pkl')
        joblib.dump(reg_model, 'models/regression_model.pkl')
        joblib.dump(scaler, 'models/scaler.pkl')
        joblib.dump(feature_names, 'models/feature_names.pkl')
        
        logger.info("Models and scaler saved successfully")
    except Exception as e:
        logger.error(f"Error saving models: {str(e)}")
        raise

def main():
    """Main function to run the training pipeline"""
    try:
        # Load and clean data
        df = load_and_clean_data('data/irrigation_data.csv')
        
        # Handle missing values
        df_cleaned = handle_missing_values(df)
        
        # Create advanced features
        df_with_features = create_advanced_features(df_cleaned)
        
        # Prepare data for training
        X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test, \
        scaler, feature_names = prepare_data(df_with_features)
        
        # Train models
        clf_model, reg_model = train_models(X_train, X_test, y_class_train, y_class_test,
                                          y_reg_train, y_reg_test)
        
        # Save models
        save_models(clf_model, reg_model, scaler, feature_names)
        
        logger.info("Training pipeline completed successfully")
    except Exception as e:
        logger.error(f"Error in main pipeline: {str(e)}")
        raise

if __name__ == "__main__":
    main() 