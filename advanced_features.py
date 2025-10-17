import pandas as pd
import numpy as np
from typing import Dict, List

class AdvancedFeatureEngineer:
    """Advanced feature engineering for improved bid prediction"""
    
    def __init__(self):
        self.driver_stats = {}
        self.user_stats = {}
        self.time_patterns = {}
        
    def create_interaction_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Creates interaction features between key variables"""
        df = data.copy()
        
        # Price x Time interactions
        df['price_x_hour'] = df['price_increase_pct'] * df['hour']
        df['price_x_dow'] = df['price_increase_pct'] * df['dow']
        
        # Distance x Price interactions
        df['distance_x_price_ratio'] = df['distance_km'] * df['price_ratio']
        df['distance_x_price_increase'] = df['distance_km'] * df['price_increase_pct']
        
        # Rating x Price interactions
        df['rating_x_price_ratio'] = df['driver_rating'] * df['price_ratio']
        df['rating_x_price_increase'] = df['driver_rating'] * df['price_increase_pct']
        
        # Pickup x Price interactions
        df['pickup_x_price_ratio'] = df['pickup_km'] * df['price_ratio']
        
        # Speed x Price interactions
        df['speed_x_price_ratio'] = df['avg_speed'] * df['price_ratio']
        
        # Time of day categories
        df['is_morning'] = ((df['hour'] >= 6) & (df['hour'] < 12)).astype(int)
        df['is_afternoon'] = ((df['hour'] >= 12) & (df['hour'] < 18)).astype(int)
        df['is_evening'] = ((df['hour'] >= 18) & (df['hour'] < 22)).astype(int)
        df['is_night'] = ((df['hour'] >= 22) | (df['hour'] < 6)).astype(int)
        
        # Day categories
        df['is_weekday'] = (df['dow'] < 5).astype(int)
        df['is_weekend'] = (df['dow'] >= 5).astype(int)
        
        # Rush hour indicators
        df['is_morning_rush'] = ((df['hour'] >= 7) & (df['hour'] <= 9)).astype(int)
        df['is_evening_rush'] = ((df['hour'] >= 17) & (df['hour'] <= 19)).astype(int)
        df['is_rush_hour'] = (df['is_morning_rush'] | df['is_evening_rush']).astype(int)
        
        return df
    
    def create_temporal_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Creates temporal pattern features"""
        df = data.copy()
        
        # Cyclical encoding for hour and day of week
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['dow'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['dow'] / 7)
        
        # Part of month
        if 'order_timestamp' in df.columns:
            df['order_timestamp'] = pd.to_datetime(df['order_timestamp'])
            df['day_of_month'] = df['order_timestamp'].dt.day
            df['is_month_start'] = (df['day_of_month'] <= 7).astype(int)
            df['is_month_end'] = (df['day_of_month'] >= 24).astype(int)
        
        return df
    
    def create_aggregation_features(self, data: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """Creates aggregation features by driver and user"""
        df = data.copy()
        
        if is_training:
            # Driver aggregations
            driver_agg = df.groupby('driver_id').agg({
                'price_increase_pct': ['mean', 'std', 'min', 'max'],
                'is_done': lambda x: (x == 'done').mean(),
                'driver_rating': 'first'
            }).reset_index()
            
            driver_agg.columns = ['driver_id', 'driver_avg_price_increase', 'driver_std_price_increase',
                                 'driver_min_price_increase', 'driver_max_price_increase',
                                 'driver_acceptance_rate', 'driver_rating_base']
            
            self.driver_stats = driver_agg.set_index('driver_id').to_dict('index')
            
            # User aggregations
            user_agg = df.groupby('user_id').agg({
                'price_increase_pct': ['mean', 'std'],
                'is_done': lambda x: (x == 'done').mean(),
                'price_start_local': 'mean'
            }).reset_index()
            
            user_agg.columns = ['user_id', 'user_avg_price_increase_accepted', 'user_std_price_increase',
                               'user_acceptance_rate', 'user_avg_start_price']
            
            self.user_stats = user_agg.set_index('user_id').to_dict('index')
        
        # Apply aggregations
        if 'driver_id' in df.columns:
            df['driver_avg_price_increase'] = df['driver_id'].map(
                lambda x: self.driver_stats.get(x, {}).get('driver_avg_price_increase', df['price_increase_pct'].mean())
            )
            df['driver_acceptance_rate'] = df['driver_id'].map(
                lambda x: self.driver_stats.get(x, {}).get('driver_acceptance_rate', 0.5)
            )
            df['driver_std_price_increase'] = df['driver_id'].map(
                lambda x: self.driver_stats.get(x, {}).get('driver_std_price_increase', df['price_increase_pct'].std())
            )
        
        if 'user_id' in df.columns:
            df['user_avg_price_increase_accepted'] = df['user_id'].map(
                lambda x: self.user_stats.get(x, {}).get('user_avg_price_increase_accepted', df['price_increase_pct'].mean())
            )
            df['user_acceptance_rate'] = df['user_id'].map(
                lambda x: self.user_stats.get(x, {}).get('user_acceptance_rate', 0.5)
            )
            df['user_avg_start_price'] = df['user_id'].map(
                lambda x: self.user_stats.get(x, {}).get('user_avg_start_price', df['price_start_local'].mean())
            )
        
        return df
    
    def create_distance_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Creates distance-related features"""
        df = data.copy()
        
        # Distance bins
        df['is_short_trip'] = (df['distance_km'] < 3).astype(int)
        df['is_medium_trip'] = ((df['distance_km'] >= 3) & (df['distance_km'] < 10)).astype(int)
        df['is_long_trip'] = (df['distance_km'] >= 10).astype(int)
        
        # Pickup distance relative to trip distance
        df['pickup_ratio'] = np.where(df['distance_km'] > 0, 
                                      df['pickup_km'] / df['distance_km'], 0)
        
        # Total distance (pickup + trip)
        df['total_distance'] = df['pickup_km'] + df['distance_km']
        
        # Price per kilometer
        df['price_per_km'] = np.where(df['distance_km'] > 0,
                                      df['price_bid_local'] / df['distance_km'], 0)
        df['start_price_per_km'] = np.where(df['distance_km'] > 0,
                                            df['price_start_local'] / df['distance_km'], 0)
        
        return df
    
    def create_price_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Creates advanced price-related features"""
        df = data.copy()
        
        # Price bins
        df['price_bin'] = pd.cut(df['price_bid_local'], 
                                bins=[0, 150, 250, 400, 600, np.inf],
                                labels=[0, 1, 2, 3, 4]).astype(int)
        
        # Price increase bins
        df['price_increase_bin'] = pd.cut(df['price_increase_pct'],
                                          bins=[-np.inf, 0, 10, 25, 50, np.inf],
                                          labels=[0, 1, 2, 3, 4]).astype(int)
        
        # Relative pricing features
        if 'driver_avg_price_increase' in df.columns:
            df['price_vs_driver_avg'] = df['price_increase_pct'] - df['driver_avg_price_increase']
        
        if 'user_avg_price_increase_accepted' in df.columns:
            df['price_vs_user_avg'] = df['price_increase_pct'] - df['user_avg_price_increase_accepted']
        
        return df
    
    def create_all_features(self, data: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """Creates all advanced features"""
        df = data.copy()
        
        # Ensure basic features exist
        if 'price_increase_pct' not in df.columns:
            df['price_increase_pct'] = ((df['price_bid_local'] - df['price_start_local']) / 
                                       df['price_start_local']) * 100
        
        if 'price_ratio' not in df.columns:
            df['price_ratio'] = df['price_bid_local'] / df['price_start_local']
        
        if 'distance_km' not in df.columns:
            df['distance_km'] = df['distance_in_meters'] / 1000
        
        if 'pickup_km' not in df.columns:
            df['pickup_km'] = df['pickup_in_meters'] / 1000
        
        if 'duration_min' not in df.columns:
            df['duration_min'] = df['duration_in_seconds'] / 60
        
        if 'avg_speed' not in df.columns:
            df['avg_speed'] = np.where(df['duration_in_seconds'] > 0,
                                       df['distance_in_meters'] / df['duration_in_seconds'], 0)
        
        # Time features
        if 'order_timestamp' in df.columns:
            df['order_timestamp'] = pd.to_datetime(df['order_timestamp'])
            if 'hour' not in df.columns:
                df['hour'] = df['order_timestamp'].dt.hour
            if 'dow' not in df.columns:
                df['dow'] = df['order_timestamp'].dt.dayofweek
            if 'month' not in df.columns:
                df['month'] = df['order_timestamp'].dt.month
        
        # Create advanced features
        df = self.create_temporal_features(df)
        df = self.create_aggregation_features(df, is_training)
        df = self.create_distance_features(df)
        df = self.create_price_features(df)
        df = self.create_interaction_features(df)
        
        return df
    
    def get_feature_columns(self) -> List[str]:
        """Returns list of all feature columns to use"""
        base_features = [
            'price_start_local', 'price_bid_local', 'price_increase_pct', 'price_ratio',
            'distance_km', 'pickup_km', 'duration_min', 'avg_speed',
            'driver_rating', 'hour', 'dow', 'month'
        ]
        
        temporal_features = [
            'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
            'is_morning', 'is_afternoon', 'is_evening', 'is_night',
            'is_weekday', 'is_weekend', 'is_rush_hour'
        ]
        
        aggregation_features = [
            'driver_avg_price_increase', 'driver_acceptance_rate', 'driver_std_price_increase',
            'user_avg_price_increase_accepted', 'user_acceptance_rate'
        ]
        
        distance_features = [
            'is_short_trip', 'is_medium_trip', 'is_long_trip',
            'pickup_ratio', 'total_distance', 'price_per_km'
        ]
        
        price_features = [
            'price_bin', 'price_increase_bin'
        ]
        
        interaction_features = [
            'price_x_hour', 'distance_x_price_ratio', 'rating_x_price_ratio',
            'distance_x_price_increase', 'rating_x_price_increase'
        ]
        
        return (base_features + temporal_features + aggregation_features + 
                distance_features + price_features + interaction_features)
