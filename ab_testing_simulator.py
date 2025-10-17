import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class ABTestingSimulator:
    """Simulates A/B testing to evaluate pricing strategy impact"""
    
    def __init__(self, predictor):
        self.predictor = predictor
        self.results = {}
        
    def simulate_strategy(self, 
                         data: pd.DataFrame, 
                         strategy: str = 'optimal',
                         sample_size: int = 1000) -> Dict:
        """
        Simulates a pricing strategy on historical data
        
        Args:
            data: Historical orders data
            strategy: 'baseline', 'conservative', 'optimal', 'risky'
            sample_size: Number of orders to simulate
            
        Returns:
            Dictionary with simulation results
        """
        # Sample data
        sample_data = data.sample(min(sample_size, len(data)), random_state=42)
        results = []
        
        for idx, order in sample_data.iterrows():
            start_price = order['price_start_local']
            actual_bid = order['price_bid_local']
            actual_outcome = order['is_done']
            
            # Determine recommended price based on strategy
            if strategy == 'baseline':
                recommended_price = actual_bid  # Use actual historical bid
            elif strategy == 'conservative':
                recommended_price = start_price * 1.1  # 10% increase
            elif strategy == 'optimal':
                # Find optimal price using predictor
                recommended_price = self._find_optimal_price(order, start_price)
            elif strategy == 'risky':
                recommended_price = start_price * 1.5  # 50% increase
            else:
                raise ValueError(f"Unknown strategy: {strategy}")
            
            # Predict probability for recommended price
            order_features = {
                'price_start_local': start_price,
                'price_bid_local': recommended_price,
                'distance_in_meters': order['distance_in_meters'],
                'duration_in_seconds': order['duration_in_seconds'],
                'driver_rating': order['driver_rating'],
                'pickup_in_meters': order['pickup_in_meters'],
                'hour': pd.to_datetime(order['order_timestamp']).hour,
                'dow': pd.to_datetime(order['order_timestamp']).dayofweek,
                'price_increase_pct': ((recommended_price - start_price) / start_price) * 100
            }
            
            predicted_prob = self.predictor.predict_probability(order_features)
            expected_revenue = recommended_price * predicted_prob
            
            # Actual outcome for baseline
            actual_revenue = actual_bid if actual_outcome == 'done' else 0
            
            results.append({
                'order_id': order.get('order_id', idx),
                'start_price': start_price,
                'actual_bid': actual_bid,
                'recommended_price': recommended_price,
                'predicted_probability': predicted_prob,
                'expected_revenue': expected_revenue,
                'actual_outcome': actual_outcome,
                'actual_revenue': actual_revenue,
                'strategy': strategy
            })
        
        results_df = pd.DataFrame(results)
        
        # Calculate summary statistics
        summary = {
            'strategy': strategy,
            'total_orders': len(results_df),
            'avg_recommended_price': results_df['recommended_price'].mean(),
            'avg_predicted_probability': results_df['predicted_probability'].mean(),
            'total_expected_revenue': results_df['expected_revenue'].sum(),
            'avg_expected_revenue': results_df['expected_revenue'].mean(),
            'avg_price_increase_pct': ((results_df['recommended_price'] - results_df['start_price']) / 
                                       results_df['start_price'] * 100).mean(),
            'baseline_total_revenue': results_df['actual_revenue'].sum(),
            'baseline_avg_revenue': results_df['actual_revenue'].mean(),
            'revenue_lift': ((results_df['expected_revenue'].sum() - results_df['actual_revenue'].sum()) / 
                           results_df['actual_revenue'].sum() * 100) if results_df['actual_revenue'].sum() > 0 else 0,
            'details': results_df
        }
        
        return summary
    
    def _find_optimal_price(self, order: pd.Series, start_price: float) -> float:
        """Finds optimal price for a single order"""
        from scipy.optimize import minimize_scalar
        
        def negative_expected_revenue(price):
            order_features = {
                'price_start_local': start_price,
                'price_bid_local': price,
                'distance_in_meters': order['distance_in_meters'],
                'duration_in_seconds': order['duration_in_seconds'],
                'driver_rating': order['driver_rating'],
                'pickup_in_meters': order['pickup_in_meters'],
                'hour': pd.to_datetime(order['order_timestamp']).hour,
                'dow': pd.to_datetime(order['order_timestamp']).dayofweek,
                'price_increase_pct': ((price - start_price) / start_price) * 100
            }
            
            prob = self.predictor.predict_probability(order_features)
            return -(price * prob)
        
        result = minimize_scalar(
            negative_expected_revenue,
            bounds=(start_price, start_price * 2),
            method='bounded'
        )
        
        return result.x
    
    def run_ab_test(self, 
                    data: pd.DataFrame,
                    control_strategy: str = 'baseline',
                    treatment_strategy: str = 'optimal',
                    sample_size: int = 1000) -> Dict:
        """
        Runs A/B test comparing two strategies
        
        Args:
            data: Historical orders data
            control_strategy: Control group strategy
            treatment_strategy: Treatment group strategy
            sample_size: Sample size per group
            
        Returns:
            Dictionary with A/B test results
        """
        # Run simulations
        control_results = self.simulate_strategy(data, control_strategy, sample_size)
        treatment_results = self.simulate_strategy(data, treatment_strategy, sample_size)
        
        # Calculate metrics
        control_revenue = control_results['avg_expected_revenue']
        treatment_revenue = treatment_results['avg_expected_revenue']
        
        # Statistical significance (simplified t-test)
        control_std = control_results['details']['expected_revenue'].std()
        treatment_std = treatment_results['details']['expected_revenue'].std()
        
        # Calculate lift
        revenue_lift = ((treatment_revenue - control_revenue) / control_revenue * 100) if control_revenue > 0 else 0
        
        # Determine winner
        is_significant = abs(revenue_lift) > 5  # Simplified: >5% difference is significant
        winner = treatment_strategy if revenue_lift > 0 else control_strategy
        
        ab_results = {
            'control': {
                'strategy': control_strategy,
                'avg_revenue': control_revenue,
                'total_revenue': control_results['total_expected_revenue'],
                'avg_probability': control_results['avg_predicted_probability'],
                'avg_price': control_results['avg_recommended_price']
            },
            'treatment': {
                'strategy': treatment_strategy,
                'avg_revenue': treatment_revenue,
                'total_revenue': treatment_results['total_expected_revenue'],
                'avg_probability': treatment_results['avg_predicted_probability'],
                'avg_price': treatment_results['avg_recommended_price']
            },
            'lift': {
                'revenue_lift_pct': revenue_lift,
                'revenue_lift_absolute': treatment_revenue - control_revenue,
                'is_significant': is_significant,
                'winner': winner
            },
            'sample_size': sample_size,
            'control_details': control_results['details'],
            'treatment_details': treatment_results['details']
        }
        
        return ab_results
    
    def compare_all_strategies(self, data: pd.DataFrame, sample_size: int = 1000) -> Dict:
        """Compares all pricing strategies"""
        strategies = ['baseline', 'conservative', 'optimal', 'risky']
        results = {}
        
        for strategy in strategies:
            results[strategy] = self.simulate_strategy(data, strategy, sample_size)
        
        # Create comparison summary
        comparison = pd.DataFrame([
            {
                'strategy': strategy,
                'avg_revenue': res['avg_expected_revenue'],
                'total_revenue': res['total_expected_revenue'],
                'avg_probability': res['avg_predicted_probability'],
                'avg_price': res['avg_recommended_price'],
                'avg_price_increase': res['avg_price_increase_pct']
            }
            for strategy, res in results.items()
        ])
        
        comparison = comparison.sort_values('avg_revenue', ascending=False)
        
        return {
            'comparison': comparison,
            'detailed_results': results
        }
    
    def visualize_ab_test(self, ab_results: Dict) -> go.Figure:
        """Creates visualization for A/B test results"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Средняя выручка по группам',
                'Вероятность принятия',
                'Распределение выручки (Control)',
                'Распределение выручки (Treatment)'
            ),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "histogram"}, {"type": "histogram"}]]
        )
        
        # Revenue comparison
        fig.add_trace(
            go.Bar(
                x=[ab_results['control']['strategy'], ab_results['treatment']['strategy']],
                y=[ab_results['control']['avg_revenue'], ab_results['treatment']['avg_revenue']],
                marker_color=['blue', 'green'],
                text=[f"{ab_results['control']['avg_revenue']:.0f} ₽", 
                      f"{ab_results['treatment']['avg_revenue']:.0f} ₽"],
                textposition='outside'
            ),
            row=1, col=1
        )
        
        # Probability comparison
        fig.add_trace(
            go.Bar(
                x=[ab_results['control']['strategy'], ab_results['treatment']['strategy']],
                y=[ab_results['control']['avg_probability'] * 100, 
                   ab_results['treatment']['avg_probability'] * 100],
                marker_color=['blue', 'green'],
                text=[f"{ab_results['control']['avg_probability']*100:.1f}%", 
                      f"{ab_results['treatment']['avg_probability']*100:.1f}%"],
                textposition='outside'
            ),
            row=1, col=2
        )
        
        # Revenue distribution - Control
        fig.add_trace(
            go.Histogram(
                x=ab_results['control_details']['expected_revenue'],
                name='Control',
                marker_color='blue',
                opacity=0.7
            ),
            row=2, col=1
        )
        
        # Revenue distribution - Treatment
        fig.add_trace(
            go.Histogram(
                x=ab_results['treatment_details']['expected_revenue'],
                name='Treatment',
                marker_color='green',
                opacity=0.7
            ),
            row=2, col=2
        )
        
        fig.update_xaxes(title_text="Стратегия", row=1, col=1)
        fig.update_xaxes(title_text="Стратегия", row=1, col=2)
        fig.update_xaxes(title_text="Ожидаемая выручка (₽)", row=2, col=1)
        fig.update_xaxes(title_text="Ожидаемая выручка (₽)", row=2, col=2)
        
        fig.update_yaxes(title_text="Средняя выручка (₽)", row=1, col=1)
        fig.update_yaxes(title_text="Вероятность (%)", row=1, col=2)
        fig.update_yaxes(title_text="Количество", row=2, col=1)
        fig.update_yaxes(title_text="Количество", row=2, col=2)
        
        fig.update_layout(
            title_text=f"A/B Test Results - Lift: {ab_results['lift']['revenue_lift_pct']:.1f}%",
            showlegend=False,
            height=800
        )
        
        return fig
    
    def calculate_required_sample_size(self, 
                                      baseline_conversion: float,
                                      minimum_detectable_effect: float,
                                      significance_level: float = 0.05,
                                      power: float = 0.8) -> int:
        """
        Calculates required sample size for A/B test
        
        Args:
            baseline_conversion: Current conversion rate (e.g., 0.7 for 70%)
            minimum_detectable_effect: Minimum effect to detect (e.g., 0.05 for 5% lift)
            significance_level: Alpha (default 0.05)
            power: Statistical power (default 0.8)
            
        Returns:
            Required sample size per group
        """
        from scipy.stats import norm
        
        p1 = baseline_conversion
        p2 = p1 * (1 + minimum_detectable_effect)
        
        # Pooled probability
        p_pool = (p1 + p2) / 2
        
        # Z-scores
        z_alpha = norm.ppf(1 - significance_level / 2)
        z_beta = norm.ppf(power)
        
        # Sample size calculation
        n = (2 * p_pool * (1 - p_pool) * (z_alpha + z_beta) ** 2) / ((p2 - p1) ** 2)
        
        return int(np.ceil(n))
