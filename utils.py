import pandas as pd
import numpy as np
import os
from typing import Tuple, Optional

def load_data(filename: str) -> pd.DataFrame:
    """
    Loads the training data from CSV file
    
    Args:
        filename: Name of the CSV file
        
    Returns:
        pandas DataFrame with the loaded data
    """
    if not os.path.exists(filename):
        # Try alternative paths
        alternative_paths = [
            f"attached_assets/{filename}",
            f"./{filename}",
            filename
        ]
        
        for path in alternative_paths:
            if os.path.exists(path):
                filename = path
                break
        else:
            raise FileNotFoundError(f"Could not find data file: {filename}")
    
    # Load data
    data = pd.read_csv(filename)
    
    # Remove the trailing comma issue in CSV if present
    if data.columns[-1] == '':
        data = data.iloc[:, :-1]
    
    # Basic data validation
    required_columns = [
        'order_id', 'order_timestamp', 'price_start_local', 'price_bid_local', 
        'is_done', 'driver_rating', 'distance_in_meters', 'duration_in_seconds'
    ]
    
    missing_columns = [col for col in required_columns if col not in data.columns]
    if missing_columns:
        print(f"Warning: Missing columns: {missing_columns}")
    
    print(f"Loaded {len(data)} records from {filename}")
    return data

def preprocess_data(data: pd.DataFrame, is_test: bool = False) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Preprocesses the data for model training or prediction
    
    Args:
        data: Raw data DataFrame
        is_test: Whether this is test data (no target variable)
        
    Returns:
        Tuple of (features_df, target_series)
    """
    processed_data = data.copy()
    
    # Handle missing values
    processed_data = processed_data.fillna({
        'driver_rating': processed_data.get('driver_rating', pd.Series([4.8])).median(),
        'pickup_in_meters': 0,
        'pickup_in_seconds': 0,
        'carname': 'unknown',
        'carmodel': 'unknown',
        'platform': 'unknown'
    })
    
    # Convert timestamps
    if 'order_timestamp' in processed_data.columns:
        processed_data['order_timestamp'] = pd.to_datetime(processed_data['order_timestamp'])
    
    if 'tender_timestamp' in processed_data.columns:
        processed_data['tender_timestamp'] = pd.to_datetime(processed_data['tender_timestamp'])
    
    # Prepare features
    X = processed_data
    
    # Prepare target variable (if not test data)
    y = None
    if not is_test and 'is_done' in processed_data.columns:
        y = (processed_data['is_done'] == 'done').astype(int)
    
    return X, y

def calculate_business_metrics(data: pd.DataFrame) -> dict:
    """
    Calculates key business metrics from the data
    
    Args:
        data: DataFrame with order data
        
    Returns:
        Dictionary with business metrics
    """
    metrics = {}
    
    # Basic counts
    metrics['total_orders'] = len(data)
    metrics['total_drivers'] = data['driver_id'].nunique() if 'driver_id' in data.columns else 0
    metrics['total_passengers'] = data['user_id'].nunique() if 'user_id' in data.columns else 0
    
    # Acceptance metrics
    if 'is_done' in data.columns:
        metrics['acceptance_rate'] = (data['is_done'] == 'done').mean()
        metrics['cancellation_rate'] = (data['is_done'] == 'cancel').mean()
    
    # Price metrics
    if 'price_start_local' in data.columns and 'price_bid_local' in data.columns:
        metrics['avg_start_price'] = data['price_start_local'].mean()
        metrics['avg_bid_price'] = data['price_bid_local'].mean()
        
        price_increases = ((data['price_bid_local'] - data['price_start_local']) / data['price_start_local']) * 100
        metrics['avg_price_increase_pct'] = price_increases.mean()
        metrics['median_price_increase_pct'] = price_increases.median()
    
    # Trip metrics
    if 'distance_in_meters' in data.columns:
        metrics['avg_distance_km'] = (data['distance_in_meters'] / 1000).mean()
        
    if 'duration_in_seconds' in data.columns:
        metrics['avg_duration_min'] = (data['duration_in_seconds'] / 60).mean()
    
    # Driver rating metrics
    if 'driver_rating' in data.columns:
        metrics['avg_driver_rating'] = data['driver_rating'].mean()
        metrics['high_rated_drivers_pct'] = (data['driver_rating'] >= 4.8).mean()
    
    return metrics

def create_sample_order(start_price: float = 300, distance_km: float = 5, 
                       driver_rating: float = 4.8) -> dict:
    """
    Creates a sample order for testing
    
    Args:
        start_price: Initial price offered by passenger
        distance_km: Distance in kilometers
        driver_rating: Driver rating
        
    Returns:
        Dictionary with sample order parameters
    """
    return {
        'price_start_local': start_price,
        'distance_in_meters': distance_km * 1000,
        'duration_in_seconds': max(300, distance_km * 120),  # Roughly 2 minutes per km
        'pickup_in_meters': np.random.uniform(500, 2000),
        'driver_rating': driver_rating,
        'hour': 12,  # Noon
        'dow': 1,    # Tuesday
        'month': 5   # May
    }

def format_currency(amount: float) -> str:
    """
    Formats amount as currency
    
    Args:
        amount: Amount to format
        
    Returns:
        Formatted currency string
    """
    return f"{amount:.0f} ₽"

def format_percentage(value: float) -> str:
    """
    Formats value as percentage
    
    Args:
        value: Value to format (0.0 to 1.0)
        
    Returns:
        Formatted percentage string
    """
    return f"{value * 100:.1f}%"

def validate_order_params(params: dict) -> bool:
    """
    Validates order parameters
    
    Args:
        params: Order parameters dictionary
        
    Returns:
        True if valid, False otherwise
    """
    required_fields = ['price_start_local', 'distance_in_meters', 'driver_rating']
    
    for field in required_fields:
        if field not in params:
            return False
        
        if not isinstance(params[field], (int, float)):
            return False
        
        if params[field] <= 0:
            return False
    
    # Additional validations
    if params['driver_rating'] > 5.0:
        return False
        
    if params['price_start_local'] > 10000:  # Sanity check
        return False
        
    return True

def get_time_of_day_category(hour: int) -> str:
    """
    Categorizes hour into time of day
    
    Args:
        hour: Hour (0-23)
        
    Returns:
        Time category string
    """
    if 6 <= hour < 12:
        return "Утро"
    elif 12 <= hour < 18:
        return "День"
    elif 18 <= hour < 22:
        return "Вечер"
    else:
        return "Ночь"

def get_day_category(dow: int) -> str:
    """
    Categorizes day of week
    
    Args:
        dow: Day of week (0=Monday, 6=Sunday)
        
    Returns:
        Day category string
    """
    if dow < 5:
        return "Будни"
    else:
        return "Выходные"

def export_predictions(predictions: np.ndarray, order_ids: list, filename: str = "predictions.csv"):
    """
    Exports predictions to CSV file
    
    Args:
        predictions: Array of predictions
        order_ids: List of order IDs
        filename: Output filename
    """
    predictions_df = pd.DataFrame({
        'order_id': order_ids,
        'prediction': predictions
    })
    
    predictions_df.to_csv(filename, index=False)
    print(f"Predictions exported to {filename}")
