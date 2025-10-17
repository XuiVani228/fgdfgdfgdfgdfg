import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

class Visualizer:
    def __init__(self):
        self.color_palette = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e',
            'success': '#2ca02c',
            'warning': '#ffbb33',
            'danger': '#d62728',
            'info': '#17a2b8'
        }
    
    def plot_price_distribution(self, data, price_column, title):
        """Creates a histogram of price distribution"""
        fig = px.histogram(
            data, 
            x=price_column,
            title=title,
            nbins=50,
            color_discrete_sequence=[self.color_palette['primary']]
        )
        
        fig.update_layout(
            xaxis_title="Цена (₽)",
            yaxis_title="Количество заказов",
            showlegend=False
        )
        
        return fig
    
    def plot_acceptance_by_time(self, data):
        """Creates plots showing acceptance rates by time"""
        # Prepare data
        data_copy = data.copy()
        data_copy['hour'] = pd.to_datetime(data_copy['order_timestamp']).dt.hour
        data_copy['dow'] = pd.to_datetime(data_copy['order_timestamp']).dt.dayofweek
        data_copy['is_accepted'] = (data_copy['is_done'] == 'done').astype(int)
        
        # Hourly acceptance
        hourly_stats = data_copy.groupby('hour')['is_accepted'].agg(['mean', 'count']).reset_index()
        hourly_stats['acceptance_pct'] = hourly_stats['mean'] * 100
        
        # Daily acceptance  
        daily_stats = data_copy.groupby('dow')['is_accepted'].agg(['mean', 'count']).reset_index()
        daily_stats['acceptance_pct'] = daily_stats['mean'] * 100
        daily_stats['dow_name'] = daily_stats['dow'].map({
            0: 'Пн', 1: 'Вт', 2: 'Ср', 3: 'Чт', 4: 'Пт', 5: 'Сб', 6: 'Вс'
        })
        
        # Create subplot
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Процент принятия по часам', 'Процент принятия по дням недели')
        )
        
        # Hourly plot
        fig.add_trace(
            go.Scatter(
                x=hourly_stats['hour'],
                y=hourly_stats['acceptance_pct'],
                mode='lines+markers',
                name='По часам',
                line=dict(color=self.color_palette['primary'])
            ),
            row=1, col=1
        )
        
        # Daily plot
        fig.add_trace(
            go.Bar(
                x=daily_stats['dow_name'],
                y=daily_stats['acceptance_pct'],
                name='По дням',
                marker_color=self.color_palette['secondary']
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            height=400,
            showlegend=False
        )
        
        fig.update_xaxes(title_text="Час дня", row=1, col=1)
        fig.update_xaxes(title_text="День недели", row=1, col=2)
        fig.update_yaxes(title_text="Процент принятия (%)", row=1, col=1)
        fig.update_yaxes(title_text="Процент принятия (%)", row=1, col=2)
        
        return fig
    
    def plot_price_vs_acceptance(self, data):
        """Creates scatter plot of price increase vs acceptance rate"""
        data_copy = data.copy()
        data_copy['price_increase_pct'] = ((data_copy['price_bid_local'] - data_copy['price_start_local']) / data_copy['price_start_local']) * 100
        data_copy['is_accepted'] = (data_copy['is_done'] == 'done').astype(int)
        
        # Create bins for price increase
        data_copy['price_bin'] = pd.cut(
            data_copy['price_increase_pct'], 
            bins=np.linspace(-20, 100, 13),
            labels=[f'{int(i)}-{int(i+10)}%' for i in np.linspace(-20, 90, 12)]
        )
        
        # Calculate acceptance rate by bin
        bin_stats = data_copy.groupby('price_bin')['is_accepted'].agg(['mean', 'count']).reset_index()
        bin_stats = bin_stats[bin_stats['count'] >= 10]  # Filter bins with sufficient data
        bin_stats['acceptance_pct'] = bin_stats['mean'] * 100
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=bin_stats['price_bin'],
            y=bin_stats['acceptance_pct'],
            marker_color=self.color_palette['primary'],
            text=bin_stats['count'],
            texttemplate='n=%{text}',
            textposition='outside'
        ))
        
        fig.update_layout(
            title='Процент принятия бидов по увеличению цены',
            xaxis_title='Увеличение цены от начальной',
            yaxis_title='Процент принятия (%)',
            showlegend=False
        )
        
        return fig
    
    def plot_optimization_curve(self, price_range, probabilities, expected_revenues, optimal_price):
        """Creates optimization curve showing price vs probability and expected revenue"""
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Probability curve
        fig.add_trace(
            go.Scatter(
                x=price_range,
                y=probabilities,
                name="Вероятность принятия",
                line=dict(color=self.color_palette['primary']),
                yaxis='y'
            )
        )
        
        # Expected revenue curve
        fig.add_trace(
            go.Scatter(
                x=price_range,
                y=expected_revenues,
                name="Ожидаемый доход",
                line=dict(color=self.color_palette['success']),
                yaxis='y2'
            )
        )
        
        # Mark optimal point
        optimal_idx = np.argmin(np.abs(price_range - optimal_price))
        fig.add_trace(
            go.Scatter(
                x=[optimal_price],
                y=[probabilities[optimal_idx]],
                mode="markers",
                marker=dict(size=12, color=self.color_palette['danger']),
                name="Оптимальная точка",
                yaxis='y'
            )
        )
        
        fig.update_xaxes(title_text="Цена бида (₽)")
        fig.update_yaxes(title_text="Вероятность принятия", secondary_y=False)
        fig.update_yaxes(title_text="Ожидаемый доход (₽)", secondary_y=True)
        
        fig.update_layout(
            title="Кривая оптимизации цены бида",
            hovermode='x unified'
        )
        
        return fig
    
    def plot_feature_importance(self, importance_data):
        """Creates horizontal bar chart of feature importance"""
        if importance_data is None or len(importance_data) == 0:
            return None
        
        # Create readable feature names
        feature_names = {
            'price_start_local': 'Начальная цена',
            'price_bid_local': 'Цена бида',
            'price_increase_pct': 'Увеличение цены (%)',
            'price_ratio': 'Отношение цен',
            'distance_km': 'Дистанция (км)',
            'pickup_km': 'Расстояние подачи (км)', 
            'duration_min': 'Длительность (мин)',
            'avg_speed': 'Средняя скорость',
            'driver_rating': 'Рейтинг водителя',
            'hour': 'Час дня',
            'dow': 'День недели',
            'month': 'Месяц',
            'response_time_sec': 'Время отклика (сек)',
            'carname_encoded': 'Марка авто',
            'carmodel_encoded': 'Модель авто',
            'platform_encoded': 'Платформа'
        }
        
        # Map feature names
        readable_names = [feature_names.get(feature, feature) for feature in importance_data.index]
        
        fig = go.Figure(go.Bar(
            x=importance_data.values,
            y=readable_names,
            orientation='h',
            marker_color=self.color_palette['primary']
        ))
        
        fig.update_layout(
            title='Важность признаков в модели',
            xaxis_title='Важность',
            yaxis_title='Признак',
            height=max(400, len(importance_data) * 25)
        )
        
        return fig
    
    def plot_roc_curve(self, roc_data, auc_score):
        """Creates ROC curve plot"""
        if roc_data is None:
            return None
        
        fig = go.Figure()
        
        # ROC curve
        fig.add_trace(go.Scatter(
            x=roc_data['fpr'],
            y=roc_data['tpr'],
            mode='lines',
            name=f'ROC кривая (AUC = {auc_score:.3f})',
            line=dict(color=self.color_palette['primary'], width=2)
        ))
        
        # Random classifier line
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode='lines',
            name='Случайный классификатор',
            line=dict(color=self.color_palette['danger'], dash='dash')
        ))
        
        fig.update_layout(
            title='ROC кривая',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            yaxis=dict(scaleanchor="x", scaleratio=1),
            xaxis=dict(range=[0, 1]),
            yaxis_range=[0, 1]
        )
        
        return fig
    
    def plot_price_recommendations(self, recommendations):
        """Creates visualization of price recommendations"""
        prices = [rec['price'] for rec in recommendations.values()]
        probabilities = [rec['probability'] * 100 for rec in recommendations.values()]
        expected_revenues = [rec['expected_revenue'] for rec in recommendations.values()]
        names = list(recommendations.keys())
        
        # Color mapping
        colors = {
            'conservative': self.color_palette['success'],
            'optimal': self.color_palette['warning'], 
            'risky': self.color_palette['danger']
        }
        
        bar_colors = [colors.get(name, self.color_palette['info']) for name in names]
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Вероятность принятия', 'Ожидаемый доход')
        )
        
        # Probability chart
        fig.add_trace(
            go.Bar(
                x=names,
                y=probabilities,
                name='Вероятность (%)',
                marker_color=bar_colors,
                text=[f'{p:.1f}%' for p in probabilities],
                textposition='outside'
            ),
            row=1, col=1
        )
        
        # Expected revenue chart
        fig.add_trace(
            go.Bar(
                x=names,
                y=expected_revenues,
                name='Ожидаемый доход (₽)',
                marker_color=bar_colors,
                text=[f'{r:.0f} ₽' for r in expected_revenues],
                textposition='outside'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            height=400,
            showlegend=False
        )
        
        fig.update_yaxes(title_text="Вероятность (%)", row=1, col=1)
        fig.update_yaxes(title_text="Ожидаемый доход (₽)", row=1, col=2)
        
        return fig
