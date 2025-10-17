import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

class DataAnalyzer:
    def __init__(self, data):
        self.data = data.copy()
        self.preprocess_data()
    
    def preprocess_data(self):
        """Preprocesses the raw data for analysis"""
        # Convert timestamps
        self.data['order_timestamp'] = pd.to_datetime(self.data['order_timestamp'])
        self.data['tender_timestamp'] = pd.to_datetime(self.data['tender_timestamp'])
        
        # Extract time features
        self.data['hour'] = self.data['order_timestamp'].dt.hour
        self.data['day_of_week'] = self.data['order_timestamp'].dt.dayofweek
        self.data['month'] = self.data['order_timestamp'].dt.month
        
        # Calculate price metrics
        self.data['price_increase'] = self.data['price_bid_local'] - self.data['price_start_local']
        self.data['price_increase_pct'] = (self.data['price_increase'] / self.data['price_start_local']) * 100
        
        # Convert distance to km
        self.data['distance_km'] = self.data['distance_in_meters'] / 1000
        self.data['pickup_km'] = self.data['pickup_in_meters'] / 1000
        
        # Binary target
        self.data['is_accepted'] = (self.data['is_done'] == 'done').astype(int)
        
        # Response time
        self.data['response_time_sec'] = (self.data['tender_timestamp'] - self.data['order_timestamp']).dt.total_seconds()
        
    def get_basic_stats(self):
        """Returns basic statistics about the dataset"""
        total_orders = len(self.data)
        acceptance_rate = self.data['is_accepted'].mean()
        avg_start_price = self.data['price_start_local'].mean()
        avg_bid_price = self.data['price_bid_local'].mean()
        avg_price_increase = self.data['price_increase_pct'].mean()
        
        return {
            'total_orders': total_orders,
            'acceptance_rate': acceptance_rate,
            'avg_start_price': avg_start_price,
            'avg_bid_price': avg_bid_price,
            'avg_price_increase': avg_price_increase
        }
    
    def analyze_price_sensitivity(self):
        """Analyzes how price increases affect acceptance rates"""
        # Create price increase bins
        self.data['price_increase_bin'] = pd.cut(
            self.data['price_increase_pct'], 
            bins=[-np.inf, -10, 0, 10, 25, 50, 100, np.inf],
            labels=['Decrease >10%', 'Decrease 0-10%', 'No change', 'Increase 0-10%', 
                   'Increase 10-25%', 'Increase 25-50%', 'Increase 50-100%', 'Increase >100%']
        )
        
        price_analysis = self.data.groupby('price_increase_bin').agg({
            'is_accepted': ['count', 'mean', 'std'],
            'price_bid_local': 'mean'
        }).round(3)
        
        return price_analysis
    
    def analyze_time_patterns(self):
        """Analyzes acceptance patterns by time"""
        # Hourly patterns
        hourly_stats = self.data.groupby('hour').agg({
            'is_accepted': ['count', 'mean'],
            'price_increase_pct': 'mean'
        }).round(3)
        
        # Daily patterns
        daily_stats = self.data.groupby('day_of_week').agg({
            'is_accepted': ['count', 'mean'],
            'price_increase_pct': 'mean'
        }).round(3)
        
        return {
            'hourly': hourly_stats,
            'daily': daily_stats
        }
    
    def analyze_driver_factors(self):
        """Analyzes how driver characteristics affect acceptance"""
        # Rating bins
        self.data['rating_bin'] = pd.cut(
            self.data['driver_rating'], 
            bins=[0, 4.5, 4.7, 4.9, 4.95, 5.0],
            labels=['<4.5', '4.5-4.7', '4.7-4.9', '4.9-4.95', '4.95-5.0']
        )
        
        driver_analysis = self.data.groupby('rating_bin').agg({
            'is_accepted': ['count', 'mean'],
            'price_increase_pct': 'mean',
            'response_time_sec': 'mean'
        }).round(3)
        
        return driver_analysis
    
    def analyze_trip_characteristics(self):
        """Analyzes how trip characteristics affect acceptance"""
        # Distance bins
        self.data['distance_bin'] = pd.cut(
            self.data['distance_km'],
            bins=[0, 2, 5, 10, 20, np.inf],
            labels=['0-2km', '2-5km', '5-10km', '10-20km', '20km+']
        )
        
        # Duration bins (in minutes)
        self.data['duration_min'] = self.data['duration_in_seconds'] / 60
        self.data['duration_bin'] = pd.cut(
            self.data['duration_min'],
            bins=[0, 10, 20, 30, 60, np.inf],
            labels=['0-10min', '10-20min', '20-30min', '30-60min', '60min+']
        )
        
        trip_analysis = {
            'distance': self.data.groupby('distance_bin').agg({
                'is_accepted': ['count', 'mean'],
                'price_increase_pct': 'mean'
            }).round(3),
            
            'duration': self.data.groupby('duration_bin').agg({
                'is_accepted': ['count', 'mean'],
                'price_increase_pct': 'mean'
            }).round(3)
        }
        
        return trip_analysis
    
    def get_correlation_matrix(self):
        """Returns correlation matrix of numerical features"""
        numerical_cols = [
            'price_start_local', 'price_bid_local', 'price_increase_pct',
            'distance_km', 'duration_in_seconds', 'pickup_km',
            'driver_rating', 'hour', 'day_of_week', 'is_accepted'
        ]
        
        correlation_matrix = self.data[numerical_cols].corr()
        return correlation_matrix
    
    def find_optimal_price_ranges(self):
        """Finds price ranges with highest expected revenue"""
        # Calculate expected revenue for different price increase ranges
        price_ranges = []
        
        for min_pct, max_pct in [(0, 10), (10, 20), (20, 30), (30, 50), (50, 100)]:
            mask = (self.data['price_increase_pct'] >= min_pct) & (self.data['price_increase_pct'] < max_pct)
            subset = self.data[mask]
            
            if len(subset) > 100:  # Ensure sufficient sample size
                avg_price = subset['price_bid_local'].mean()
                acceptance_rate = subset['is_accepted'].mean()
                expected_revenue = avg_price * acceptance_rate
                
                price_ranges.append({
                    'range': f'{min_pct}-{max_pct}%',
                    'avg_price': avg_price,
                    'acceptance_rate': acceptance_rate,
                    'expected_revenue': expected_revenue,
                    'sample_size': len(subset)
                })
        
        return pd.DataFrame(price_ranges).sort_values('expected_revenue', ascending=False)
