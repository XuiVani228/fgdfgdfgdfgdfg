import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from typing import Dict, Tuple, Optional

class PriceOptimizer:
    def __init__(self):
        self.predictor = None
        
    def set_predictor(self, predictor):
        """Sets the ML predictor to use for optimization"""
        self.predictor = predictor
        
    def calculate_expected_revenue(self, price: float, order_params: Dict) -> float:
        """Calculates expected revenue for a given price"""
        if self.predictor is None:
            raise ValueError("Predictor not set")
        
        # Create sample for prediction
        sample = order_params.copy()
        sample['price_bid_local'] = price
        sample['price_increase_pct'] = ((price - order_params['price_start_local']) / order_params['price_start_local']) * 100
        
        # Predict probability
        probability = self.predictor.predict_probability(sample)
        
        # Calculate expected revenue
        expected_revenue = price * probability
        
        return expected_revenue
    
    def optimize_price(self, order_params: Dict, start_price: float, 
                      min_multiplier: float = 1.0, max_multiplier: float = 2.0) -> Tuple[float, Dict]:
        """
        Finds the optimal bid price that maximizes expected revenue
        
        Args:
            order_params: Dictionary with order characteristics
            start_price: Initial price offered by passenger
            min_multiplier: Minimum price multiplier (default 1.0 = no increase)
            max_multiplier: Maximum price multiplier (default 2.0 = double price)
        
        Returns:
            Tuple of (optimal_price, analysis_dict)
        """
        if self.predictor is None:
            raise ValueError("Predictor not set")
        
        # Define bounds
        min_price = start_price * min_multiplier
        max_price = start_price * max_multiplier
        
        # Objective function to maximize (negative because minimize_scalar minimizes)
        def negative_expected_revenue(price):
            return -self.calculate_expected_revenue(price, order_params)
        
        # Optimize
        result = minimize_scalar(
            negative_expected_revenue,
            bounds=(min_price, max_price),
            method='bounded'
        )
        
        optimal_price = result.x
        max_expected_revenue = -result.fun
        
        # Generate analysis
        analysis = self._generate_price_analysis(order_params, start_price, optimal_price)
        
        return optimal_price, analysis
    
    def _generate_price_analysis(self, order_params: Dict, start_price: float, optimal_price: float) -> Dict:
        """Generates detailed analysis of the pricing recommendation"""
        
        # Test different price points
        price_points = np.linspace(start_price, start_price * 2, 20)
        analysis_data = []
        
        for price in price_points:
            sample = order_params.copy()
            sample['price_bid_local'] = price
            sample['price_increase_pct'] = ((price - start_price) / start_price) * 100
            
            probability = self.predictor.predict_probability(sample)
            expected_revenue = price * probability
            
            analysis_data.append({
                'price': price,
                'probability': probability,
                'expected_revenue': expected_revenue,
                'price_increase_pct': sample['price_increase_pct']
            })
        
        analysis_df = pd.DataFrame(analysis_data)
        
        # Find key price points
        conservative_price = start_price * 1.1  # 10% increase
        risky_price = start_price * 1.5  # 50% increase
        
        # Calculate metrics for key prices
        def get_metrics_for_price(price):
            sample = order_params.copy()
            sample['price_bid_local'] = price
            sample['price_increase_pct'] = ((price - start_price) / start_price) * 100
            
            prob = self.predictor.predict_probability(sample)
            revenue = price * prob
            
            return {
                'price': price,
                'probability': prob,
                'expected_revenue': revenue,
                'price_increase_pct': sample['price_increase_pct']
            }
        
        analysis = {
            'price_curve': analysis_df,
            'optimal': get_metrics_for_price(optimal_price),
            'conservative': get_metrics_for_price(conservative_price),
            'risky': get_metrics_for_price(risky_price),
            'base_price': start_price
        }
        
        return analysis
    
    def get_price_recommendations(self, order_params: Dict, start_price: float) -> Dict:
        """
        Gets three price recommendations: conservative, optimal, and risky
        
        Returns:
            Dictionary with three recommendations
        """
        # Get optimal price
        optimal_price, analysis = self.optimize_price(order_params, start_price)
        
        # Define recommendation levels
        conservative_price = start_price * 1.1  # 10% increase
        risky_price = min(start_price * 1.6, optimal_price * 1.3)  # 60% increase or 30% above optimal
        
        # Calculate metrics for each
        recommendations = {}
        
        for name, price in [('conservative', conservative_price), 
                          ('optimal', optimal_price), 
                          ('risky', risky_price)]:
            
            sample = order_params.copy()
            sample['price_bid_local'] = price
            sample['price_increase_pct'] = ((price - start_price) / start_price) * 100
            
            probability = self.predictor.predict_probability(sample)
            expected_revenue = price * probability
            
            recommendations[name] = {
                'price': price,
                'probability': probability,
                'expected_revenue': expected_revenue,
                'price_increase_pct': sample['price_increase_pct'],
                'confidence_level': self._get_confidence_level(probability)
            }
        
        return recommendations
    
    def _get_confidence_level(self, probability: float) -> str:
        """Converts probability to confidence level description"""
        if probability >= 0.8:
            return "Высокая"
        elif probability >= 0.6:
            return "Средняя"
        elif probability >= 0.4:
            return "Низкая"
        else:
            return "Очень низкая"
    
    def simulate_pricing_strategy(self, orders_data: pd.DataFrame, 
                                strategy: str = 'optimal') -> Dict:
        """
        Simulates the performance of different pricing strategies
        
        Args:
            orders_data: Historical orders data
            strategy: 'conservative', 'optimal', 'risky', or 'current'
            
        Returns:
            Dictionary with simulation results
        """
        if self.predictor is None:
            raise ValueError("Predictor not set")
        
        results = []
        
        for _, order in orders_data.sample(min(1000, len(orders_data))).iterrows():
            order_params = {
                'price_start_local': order['price_start_local'],
                'distance_in_meters': order['distance_in_meters'],
                'duration_in_seconds': order['duration_in_seconds'],
                'pickup_in_meters': order['pickup_in_meters'],
                'driver_rating': order['driver_rating'],
                'hour': pd.to_datetime(order['order_timestamp']).hour if 'order_timestamp' in order else 12,
                'dow': pd.to_datetime(order['order_timestamp']).dayofweek if 'order_timestamp' in order else 1
            }
            
            start_price = order['price_start_local']
            
            if strategy == 'current':
                # Use actual historical bid
                recommended_price = order['price_bid_local']
            elif strategy == 'conservative':
                recommended_price = start_price * 1.1
            elif strategy == 'risky':
                recommended_price = start_price * 1.5
            else:  # optimal
                recommended_price, _ = self.optimize_price(order_params, start_price)
            
            # Predict probability for recommended price
            sample = order_params.copy()
            sample['price_bid_local'] = recommended_price
            sample['price_increase_pct'] = ((recommended_price - start_price) / start_price) * 100
            
            probability = self.predictor.predict_probability(sample)
            expected_revenue = recommended_price * probability
            
            results.append({
                'order_id': order.get('order_id', len(results)),
                'start_price': start_price,
                'recommended_price': recommended_price,
                'probability': probability,
                'expected_revenue': expected_revenue,
                'actual_outcome': order.get('is_done', 'unknown')
            })
        
        results_df = pd.DataFrame(results)
        
        # Calculate summary statistics
        summary = {
            'total_orders': len(results_df),
            'avg_probability': results_df['probability'].mean(),
            'total_expected_revenue': results_df['expected_revenue'].sum(),
            'avg_expected_revenue': results_df['expected_revenue'].mean(),
            'avg_price_increase': ((results_df['recommended_price'] - results_df['start_price']) / results_df['start_price'] * 100).mean(),
            'strategy': strategy,
            'details': results_df
        }
        
        return summary
