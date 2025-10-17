import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict

class PersonalizedRecommender:
    """Provides personalized pricing recommendations based on driver history"""
    
    def __init__(self, predictor):
        self.predictor = predictor
        self.driver_profiles = {}
        self.driver_strategies = {}
        
    def build_driver_profile(self, data: pd.DataFrame, driver_id: int) -> Dict:
        """Builds a profile for a specific driver based on historical data"""
        driver_data = data[data['driver_id'] == driver_id].copy()
        
        if len(driver_data) == 0:
            return None
        
        # Calculate historical metrics
        profile = {
            'driver_id': driver_id,
            'total_bids': len(driver_data),
            'acceptance_rate': (driver_data['is_done'] == 'done').mean(),
            'avg_bid_price': driver_data['price_bid_local'].mean(),
            'avg_start_price': driver_data['price_start_local'].mean(),
            'avg_price_increase_pct': ((driver_data['price_bid_local'] - driver_data['price_start_local']) / 
                                       driver_data['price_start_local'] * 100).mean(),
            'successful_bids': len(driver_data[driver_data['is_done'] == 'done']),
            'rating': driver_data['driver_rating'].iloc[0] if 'driver_rating' in driver_data.columns else 4.8,
            'preferred_distances': driver_data['distance_in_meters'].median() / 1000,
            'active_hours': self._get_active_hours(driver_data),
            'risk_profile': self._calculate_risk_profile(driver_data),
            'best_performing_conditions': self._find_best_conditions(driver_data)
        }
        
        return profile
    
    def _get_active_hours(self, driver_data: pd.DataFrame) -> List[int]:
        """Gets driver's most active hours"""
        driver_data['hour'] = pd.to_datetime(driver_data['order_timestamp']).dt.hour
        hour_counts = driver_data['hour'].value_counts()
        return hour_counts.head(5).index.tolist()
    
    def _calculate_risk_profile(self, driver_data: pd.DataFrame) -> str:
        """Determines driver's risk profile based on historical behavior"""
        avg_increase = ((driver_data['price_bid_local'] - driver_data['price_start_local']) / 
                       driver_data['price_start_local'] * 100).mean()
        
        if avg_increase < 10:
            return 'conservative'
        elif avg_increase < 30:
            return 'moderate'
        else:
            return 'aggressive'
    
    def _find_best_conditions(self, driver_data: pd.DataFrame) -> Dict:
        """Finds conditions where driver performs best"""
        successful_bids = driver_data[driver_data['is_done'] == 'done']
        
        if len(successful_bids) == 0:
            return {}
        
        conditions = {
            'best_hour': pd.to_datetime(successful_bids['order_timestamp']).dt.hour.mode()[0] if len(successful_bids) > 0 else 12,
            'best_distance_range': (successful_bids['distance_in_meters'].quantile(0.25) / 1000,
                                   successful_bids['distance_in_meters'].quantile(0.75) / 1000),
            'optimal_price_increase': ((successful_bids['price_bid_local'] - successful_bids['price_start_local']) / 
                                      successful_bids['price_start_local'] * 100).median()
        }
        
        return conditions
    
    def build_all_driver_profiles(self, data: pd.DataFrame):
        """Builds profiles for all drivers in the dataset"""
        unique_drivers = data['driver_id'].unique()
        
        for driver_id in unique_drivers:
            profile = self.build_driver_profile(data, driver_id)
            if profile:
                self.driver_profiles[driver_id] = profile
        
        print(f"Built profiles for {len(self.driver_profiles)} drivers")
    
    def get_personalized_recommendation(self, 
                                       driver_id: int,
                                       order_params: Dict,
                                       use_driver_strategy: bool = True) -> Dict:
        """
        Gets personalized price recommendation for a specific driver
        
        Args:
            driver_id: Driver identifier
            order_params: Order parameters (start_price, distance, etc.)
            use_driver_strategy: Whether to use driver's historical strategy
            
        Returns:
            Personalized recommendation dictionary
        """
        # Get driver profile
        profile = self.driver_profiles.get(driver_id)
        
        if not profile:
            # Use generic recommendation if no profile exists
            return self._generic_recommendation(order_params)
        
        # Extract order details
        start_price = order_params['price_start_local']
        distance_km = order_params.get('distance_in_meters', 5000) / 1000
        hour = order_params.get('hour', 12)
        
        # Calculate base recommendation
        base_optimal_price = self._find_optimal_price(order_params)
        
        # Adjust based on driver profile
        if use_driver_strategy:
            # Use driver's historical average increase as adjustment factor
            driver_avg_increase = profile['avg_price_increase_pct']
            profile_recommended_price = start_price * (1 + driver_avg_increase / 100)
            
            # Blend optimal and profile-based recommendations
            # Weight more toward optimal if driver's acceptance rate is low
            weight_optimal = 0.3 + (0.4 * (1 - profile['acceptance_rate']))
            weight_profile = 1 - weight_optimal
            
            personalized_price = (base_optimal_price * weight_optimal + 
                                 profile_recommended_price * weight_profile)
        else:
            personalized_price = base_optimal_price
        
        # Check if conditions match driver's best performing conditions
        conditions_match = self._check_favorable_conditions(profile, order_params)
        
        # If conditions are favorable, can be slightly more aggressive
        if conditions_match['is_favorable']:
            confidence_boost = 1.05  # 5% boost
            personalized_price *= confidence_boost
        
        # Calculate probability and expected revenue
        test_params = order_params.copy()
        test_params['price_bid_local'] = personalized_price
        test_params['price_increase_pct'] = ((personalized_price - start_price) / start_price) * 100
        
        probability = self.predictor.predict_probability(test_params)
        expected_revenue = personalized_price * probability
        
        recommendation = {
            'driver_id': driver_id,
            'recommended_price': personalized_price,
            'probability': probability,
            'expected_revenue': expected_revenue,
            'driver_acceptance_rate': profile['acceptance_rate'],
            'driver_risk_profile': profile['risk_profile'],
            'conditions_favorable': conditions_match['is_favorable'],
            'reasoning': self._generate_reasoning(profile, order_params, personalized_price, conditions_match)
        }
        
        return recommendation
    
    def _generic_recommendation(self, order_params: Dict) -> Dict:
        """Generic recommendation for new drivers without history"""
        optimal_price = self._find_optimal_price(order_params)
        
        test_params = order_params.copy()
        test_params['price_bid_local'] = optimal_price
        test_params['price_increase_pct'] = ((optimal_price - order_params['price_start_local']) / 
                                             order_params['price_start_local']) * 100
        
        probability = self.predictor.predict_probability(test_params)
        
        return {
            'driver_id': None,
            'recommended_price': optimal_price,
            'probability': probability,
            'expected_revenue': optimal_price * probability,
            'driver_acceptance_rate': None,
            'driver_risk_profile': 'unknown',
            'conditions_favorable': False,
            'reasoning': "Рекомендация основана на общей модели (нет истории водителя)"
        }
    
    def _find_optimal_price(self, order_params: Dict) -> float:
        """Finds optimal price using the predictor"""
        from scipy.optimize import minimize_scalar
        
        start_price = order_params['price_start_local']
        
        def negative_expected_revenue(price):
            test_params = order_params.copy()
            test_params['price_bid_local'] = price
            test_params['price_increase_pct'] = ((price - start_price) / start_price) * 100
            
            prob = self.predictor.predict_probability(test_params)
            return -(price * prob)
        
        result = minimize_scalar(
            negative_expected_revenue,
            bounds=(start_price, start_price * 2),
            method='bounded'
        )
        
        return result.x
    
    def _check_favorable_conditions(self, profile: Dict, order_params: Dict) -> Dict:
        """Checks if current order conditions match driver's best performing conditions"""
        best_conditions = profile.get('best_performing_conditions', {})
        
        if not best_conditions:
            return {'is_favorable': False, 'reasons': []}
        
        favorable_reasons = []
        
        # Check hour
        current_hour = order_params.get('hour', 12)
        if current_hour == best_conditions.get('best_hour'):
            favorable_reasons.append(f"Лучший час дня ({current_hour}:00)")
        
        # Check distance
        current_distance = order_params.get('distance_in_meters', 5000) / 1000
        distance_range = best_conditions.get('best_distance_range', (0, 100))
        if distance_range[0] <= current_distance <= distance_range[1]:
            favorable_reasons.append(f"Оптимальная дистанция ({current_distance:.1f} км)")
        
        # Check if in active hours
        if current_hour in profile.get('active_hours', []):
            favorable_reasons.append("Активное время водителя")
        
        return {
            'is_favorable': len(favorable_reasons) >= 2,
            'reasons': favorable_reasons
        }
    
    def _generate_reasoning(self, 
                           profile: Dict, 
                           order_params: Dict,
                           recommended_price: float,
                           conditions_match: Dict) -> str:
        """Generates human-readable reasoning for the recommendation"""
        start_price = order_params['price_start_local']
        increase_pct = ((recommended_price - start_price) / start_price) * 100
        
        reasoning_parts = []
        
        # Driver performance
        if profile['acceptance_rate'] > 0.7:
            reasoning_parts.append(f"У вас высокий процент принятия ({profile['acceptance_rate']:.0%})")
        else:
            reasoning_parts.append(f"Ваш процент принятия ({profile['acceptance_rate']:.0%}) можно улучшить")
        
        # Risk profile
        if profile['risk_profile'] == 'conservative':
            reasoning_parts.append("Вы обычно делаете консервативные ставки")
        elif profile['risk_profile'] == 'aggressive':
            reasoning_parts.append("Вы склонны к агрессивным ставкам")
        
        # Conditions
        if conditions_match['is_favorable']:
            reasoning_parts.append(f"Благоприятные условия: {', '.join(conditions_match['reasons'])}")
        
        # Recommendation
        reasoning_parts.append(f"Рекомендуем {recommended_price:.0f} ₽ (+{increase_pct:.0f}%)")
        
        return ". ".join(reasoning_parts)
    
    def compare_strategies_for_driver(self, 
                                     driver_id: int,
                                     order_params: Dict) -> Dict:
        """Compares different strategies for a specific driver"""
        strategies = {}
        
        # Generic optimal
        generic = self._generic_recommendation(order_params)
        strategies['generic'] = {
            'price': generic['recommended_price'],
            'probability': generic['probability'],
            'expected_revenue': generic['expected_revenue']
        }
        
        # Personalized
        personalized = self.get_personalized_recommendation(driver_id, order_params, use_driver_strategy=True)
        strategies['personalized'] = {
            'price': personalized['recommended_price'],
            'probability': personalized['probability'],
            'expected_revenue': personalized['expected_revenue']
        }
        
        # Driver's historical average
        profile = self.driver_profiles.get(driver_id)
        if profile:
            historical_price = order_params['price_start_local'] * (1 + profile['avg_price_increase_pct'] / 100)
            test_params = order_params.copy()
            test_params['price_bid_local'] = historical_price
            test_params['price_increase_pct'] = profile['avg_price_increase_pct']
            
            hist_prob = self.predictor.predict_probability(test_params)
            strategies['historical'] = {
                'price': historical_price,
                'probability': hist_prob,
                'expected_revenue': historical_price * hist_prob
            }
        
        return strategies
    
    def get_driver_insights(self, driver_id: int) -> Dict:
        """Gets insights and statistics for a driver"""
        profile = self.driver_profiles.get(driver_id)
        
        if not profile:
            return {'error': 'Driver profile not found'}
        
        insights = {
            'profile': profile,
            'recommendations': {
                'improve_acceptance': self._get_improvement_tips(profile),
                'optimal_conditions': profile.get('best_performing_conditions', {}),
                'suggested_adjustments': self._get_suggested_adjustments(profile)
            }
        }
        
        return insights
    
    def _get_improvement_tips(self, profile: Dict) -> List[str]:
        """Generates improvement tips for driver"""
        tips = []
        
        if profile['acceptance_rate'] < 0.6:
            tips.append("Попробуйте снизить среднее увеличение цены для повышения процента принятия")
        
        if profile['risk_profile'] == 'aggressive':
            tips.append("Ваши ставки довольно рискованные - рассмотрите более консервативный подход")
        
        if profile['total_bids'] < 50:
            tips.append("Накапливайте больше данных для более точных персонализированных рекомендаций")
        
        return tips
    
    def _get_suggested_adjustments(self, profile: Dict) -> Dict:
        """Suggests adjustments to driver's strategy"""
        suggestions = {}
        
        if profile['acceptance_rate'] < 0.5:
            # Suggest reducing price increases
            current_avg = profile['avg_price_increase_pct']
            suggestions['price_adjustment'] = f"Снизьте среднее увеличение с {current_avg:.0f}% до {current_avg * 0.8:.0f}%"
        
        if profile['risk_profile'] == 'conservative' and profile['acceptance_rate'] > 0.8:
            # Can afford to be more aggressive
            suggestions['risk_adjustment'] = "Можете позволить себе быть более агрессивными в ставках"
        
        return suggestions
