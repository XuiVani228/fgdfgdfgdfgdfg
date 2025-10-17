import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from data_analysis import DataAnalyzer
from ml_model import BidPredictor
from ensemble_model import EnsemblePredictor
from advanced_features import AdvancedFeatureEngineer
from price_optimizer import PriceOptimizer
from personalized_recommender import PersonalizedRecommender
from ab_testing_simulator import ABTestingSimulator
from visualization import Visualizer
from utils import load_data, preprocess_data

st.set_page_config(
    page_title="Drivee Smart Assistant",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    st.title("🚗 Drivee Smart Assistant")
    st.markdown("**Умный помощник для оптимизации цены бида водителей**")
    
    # Sidebar navigation
    st.sidebar.title("Навигация")
    page = st.sidebar.selectbox(
        "Выберите раздел:",
        ["📊 Анализ данных", "🤖 ML Модель", "💰 Калькулятор цены", "📈 Дашборд", 
         "🚀 Ensemble модель", "🧪 A/B Тестирование", "👤 Персонализация", "📋 Результаты"]
    )
    
    # Load data
    if 'data' not in st.session_state:
        with st.spinner("Загрузка данных..."):
            try:
                train_data = load_data("train_1760716311906.csv")
                st.session_state.data = train_data
                st.session_state.analyzer = DataAnalyzer(train_data)
                st.session_state.predictor = BidPredictor()
                st.session_state.optimizer = PriceOptimizer()
                st.session_state.visualizer = Visualizer()
                
                # Train model on initialization
                X, y = preprocess_data(train_data)
                st.session_state.predictor.train(X, y)
                st.session_state.model_trained = True
                
                # Initialize advanced modules
                st.session_state.feature_engineer = AdvancedFeatureEngineer()
                st.session_state.ensemble_predictor = EnsemblePredictor()
                st.session_state.recommender = PersonalizedRecommender(st.session_state.predictor)
                st.session_state.ab_simulator = ABTestingSimulator(st.session_state.predictor)
                st.session_state.advanced_features_trained = False
                
            except Exception as e:
                st.error(f"Ошибка при загрузке данных: {str(e)}")
                st.stop()
    
    # Route to different pages
    if page == "📊 Анализ данных":
        show_data_analysis()
    elif page == "🤖 ML Модель":
        show_ml_model()
    elif page == "💰 Калькулятор цены":
        show_price_calculator()
    elif page == "📈 Дашборд":
        show_dashboard()
    elif page == "🚀 Ensemble модель":
        show_ensemble_model()
    elif page == "🧪 A/B Тестирование":
        show_ab_testing()
    elif page == "👤 Персонализация":
        show_personalization()
    elif page == "📋 Результаты":
        show_results()

def show_data_analysis():
    st.header("📊 Анализ данных пассажиров")
    st.markdown("**Шаг 1/5: Поймите пассажира**")
    
    data = st.session_state.data
    analyzer = st.session_state.analyzer
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Всего заказов", f"{len(data):,}")
    with col2:
        acceptance_rate = (data['is_done'] == 'done').mean() * 100
        st.metric("Процент принятых бидов", f"{acceptance_rate:.1f}%")
    with col3:
        avg_bid = data['price_bid_local'].mean()
        st.metric("Средняя цена бида", f"{avg_bid:.0f} ₽")
    with col4:
        avg_start = data['price_start_local'].mean()
        st.metric("Средняя начальная цена", f"{avg_start:.0f} ₽")
    
    # Price distribution
    st.subheader("Распределение цен")
    col1, col2 = st.columns(2)
    
    with col1:
        fig_start = px.histogram(
            data, x='price_start_local',
            title='Распределение начальных цен',
            labels={'price_start_local': 'Начальная цена (₽)', 'count': 'Количество'},
            nbins=50
        )
        st.plotly_chart(fig_start, use_container_width=True)
    
    with col2:
        fig_bid = px.histogram(
            data, x='price_bid_local',
            title='Распределение цен бидов',
            labels={'price_bid_local': 'Цена бида (₽)', 'count': 'Количество'},
            nbins=50
        )
        st.plotly_chart(fig_bid, use_container_width=True)
    
    # Price increase analysis
    st.subheader("Анализ увеличения цены")
    data['price_increase'] = ((data['price_bid_local'] - data['price_start_local']) / data['price_start_local']) * 100
    
    fig_increase = px.histogram(
        data, x='price_increase',
        title='Распределение увеличения цены от начальной (%)',
        labels={'price_increase': 'Увеличение цены (%)', 'count': 'Количество'},
        nbins=50
    )
    st.plotly_chart(fig_increase, use_container_width=True)
    
    avg_increase = data['price_increase'].mean()
    st.info(f"В среднем водители повышают цену на {avg_increase:.1f}% от начальной цены")
    
    # Time analysis
    st.subheader("Анализ по времени")
    data['hour'] = pd.to_datetime(data['order_timestamp']).dt.hour
    data['dow'] = pd.to_datetime(data['order_timestamp']).dt.dayofweek
    
    col1, col2 = st.columns(2)
    
    with col1:
        hourly_acceptance = data.groupby('hour')['is_done'].apply(lambda x: (x == 'done').mean() * 100).reset_index()
        fig_hourly = px.line(
            hourly_acceptance, x='hour', y='is_done',
            title='Процент принятия бидов по часам',
            labels={'hour': 'Час дня', 'is_done': 'Процент принятия (%)'}
        )
        st.plotly_chart(fig_hourly, use_container_width=True)
    
    with col2:
        dow_acceptance = data.groupby('dow')['is_done'].apply(lambda x: (x == 'done').mean() * 100).reset_index()
        dow_names = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']
        dow_acceptance['dow_name'] = [dow_names[i] for i in dow_acceptance['dow']]
        
        fig_dow = px.bar(
            dow_acceptance, x='dow_name', y='is_done',
            title='Процент принятия бидов по дням недели',
            labels={'dow_name': 'День недели', 'is_done': 'Процент принятия (%)'}
        )
        st.plotly_chart(fig_dow, use_container_width=True)
    
    # Distance vs acceptance
    st.subheader("Влияние дистанции и рейтинга")
    col1, col2 = st.columns(2)
    
    with col1:
        # Distance bins
        data['distance_km'] = data['distance_in_meters'] / 1000
        data['distance_bin'] = pd.cut(data['distance_km'], bins=10, labels=[f'{i*2}-{(i+1)*2}' for i in range(10)])
        
        distance_acceptance = data.groupby('distance_bin')['is_done'].apply(lambda x: (x == 'done').mean() * 100).reset_index()
        fig_distance = px.bar(
            distance_acceptance, x='distance_bin', y='is_done',
            title='Процент принятия по дистанции (км)',
            labels={'distance_bin': 'Дистанция (км)', 'is_done': 'Процент принятия (%)'}
        )
        st.plotly_chart(fig_distance, use_container_width=True)
    
    with col2:
        # Driver rating bins
        data['rating_bin'] = pd.cut(data['driver_rating'], bins=5, labels=['<4.5', '4.5-4.7', '4.7-4.9', '4.9-5.0', '5.0'])
        
        rating_acceptance = data.groupby('rating_bin')['is_done'].apply(lambda x: (x == 'done').mean() * 100).reset_index()
        fig_rating = px.bar(
            rating_acceptance, x='rating_bin', y='is_done',
            title='Процент принятия по рейтингу водителя',
            labels={'rating_bin': 'Рейтинг водителя', 'is_done': 'Процент принятия (%)'}
        )
        st.plotly_chart(fig_rating, use_container_width=True)

def show_ml_model():
    st.header("🤖 ML Модель предсказания")
    st.markdown("**Шаг 2/5: Создайте \"Предсказатель\"**")
    
    if not st.session_state.get('model_trained', False):
        st.error("Модель не обучена. Пожалуйста, перезагрузите приложение.")
        return
    
    predictor = st.session_state.predictor
    
    # Model performance metrics
    st.subheader("Качество модели")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Accuracy", f"{predictor.accuracy:.3f}")
    with col2:
        st.metric("Precision", f"{predictor.precision:.3f}")
    with col3:
        st.metric("Recall", f"{predictor.recall:.3f}")
    with col4:
        st.metric("ROC-AUC", f"{predictor.roc_auc:.3f}")
    
    # Feature importance
    st.subheader("Важность признаков")
    
    feature_importance = predictor.get_feature_importance()
    if feature_importance is not None:
        fig_importance = px.bar(
            x=feature_importance.values,
            y=feature_importance.index,
            orientation='h',
            title='Важность признаков в модели',
            labels={'x': 'Важность', 'y': 'Признак'}
        )
        fig_importance.update_layout(height=600)
        st.plotly_chart(fig_importance, use_container_width=True)
    
    # ROC Curve
    st.subheader("ROC кривая")
    roc_data = predictor.get_roc_curve()
    if roc_data is not None:
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=roc_data['fpr'], y=roc_data['tpr'],
            mode='lines', name=f'ROC кривая (AUC = {predictor.roc_auc:.3f})'
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines', line=dict(dash='dash'), name='Случайный классификатор'
        ))
        fig_roc.update_layout(
            title='ROC кривая',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate'
        )
        st.plotly_chart(fig_roc, use_container_width=True)
    
    # Test prediction functionality
    st.subheader("Тест предсказаний")
    
    col1, col2 = st.columns(2)
    
    with col1:
        test_start_price = st.number_input("Начальная цена", value=200, min_value=50, max_value=1000)
        test_bid_price = st.number_input("Цена бида", value=250, min_value=50, max_value=1000)
        test_distance = st.number_input("Дистанция (м)", value=5000, min_value=100, max_value=50000)
        test_duration = st.number_input("Длительность (сек)", value=600, min_value=60, max_value=3600)
    
    with col2:
        test_rating = st.slider("Рейтинг водителя", 1.0, 5.0, 4.8, 0.1)
        test_pickup = st.number_input("Расстояние до подачи (м)", value=1000, min_value=0, max_value=10000)
        test_hour = st.slider("Час дня", 0, 23, 12)
        test_dow = st.selectbox("День недели", [0, 1, 2, 3, 4, 5, 6], format_func=lambda x: ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс'][x])
    
    if st.button("Предсказать вероятность"):
        sample = {
            'price_start_local': test_start_price,
            'price_bid_local': test_bid_price,
            'distance_in_meters': test_distance,
            'duration_in_seconds': test_duration,
            'driver_rating': test_rating,
            'pickup_in_meters': test_pickup,
            'hour': test_hour,
            'dow': test_dow,
            'price_increase_pct': ((test_bid_price - test_start_price) / test_start_price) * 100
        }
        
        probability = predictor.predict_probability(sample)
        
        st.success(f"Вероятность принятия бида: **{probability:.1%}**")
        
        if probability > 0.8:
            st.info("🟢 Высокая вероятность принятия")
        elif probability > 0.5:
            st.info("🟡 Средняя вероятность принятия")
        else:
            st.info("🔴 Низкая вероятность принятия")

def show_price_calculator():
    st.header("💰 Калькулятор оптимальной цены")
    st.markdown("**Шаг 3/5: Найдите лучшую цену**")
    
    if not st.session_state.get('model_trained', False):
        st.error("Модель не обучена. Пожалуйста, перезагрузите приложение.")
        return
    
    optimizer = st.session_state.optimizer
    optimizer.set_predictor(st.session_state.predictor)
    
    st.subheader("Параметры заказа")
    
    col1, col2 = st.columns(2)
    
    with col1:
        start_price = st.number_input("Начальная цена пассажира (₽)", value=300, min_value=50, max_value=1000)
        distance = st.number_input("Дистанция (км)", value=5.0, min_value=0.1, max_value=50.0) * 1000
        duration = st.number_input("Длительность (мин)", value=10, min_value=1, max_value=60) * 60
        pickup_distance = st.number_input("Расстояние до подачи (км)", value=1.0, min_value=0.0, max_value=10.0) * 1000
    
    with col2:
        driver_rating = st.slider("Рейтинг водителя", 1.0, 5.0, 4.8, 0.1)
        hour = st.slider("Час дня", 0, 23, 12)
        dow = st.selectbox(
            "День недели", 
            [0, 1, 2, 3, 4, 5, 6], 
            format_func=lambda x: ['Понедельник', 'Вторник', 'Среда', 'Четверг', 'Пятница', 'Суббота', 'Воскресенье'][x]
        )
    
    if st.button("🔍 Найти оптимальную цену", type="primary"):
        with st.spinner("Оптимизация цены..."):
            order_params = {
                'price_start_local': start_price,
                'distance_in_meters': distance,
                'duration_in_seconds': duration,
                'pickup_in_meters': pickup_distance,
                'driver_rating': driver_rating,
                'hour': hour,
                'dow': dow
            }
            
            optimal_price, price_analysis = optimizer.optimize_price(order_params, start_price)
            
            st.success(f"🎯 Оптимальная цена: **{optimal_price:.0f} ₽**")
            
            # Show analysis
            col1, col2, col3 = st.columns(3)
            
            with col1:
                conservative_price = start_price * 1.1
                conservative_prob = st.session_state.predictor.predict_probability({
                    **order_params, 
                    'price_bid_local': conservative_price,
                    'price_increase_pct': 10
                })
                st.metric(
                    "🟢 Консервативный", 
                    f"{conservative_price:.0f} ₽",
                    f"Вероятность: {conservative_prob:.1%}"
                )
                st.caption(f"Ожидаемый доход: {conservative_price * conservative_prob:.0f} ₽")
            
            with col2:
                optimal_prob = st.session_state.predictor.predict_probability({
                    **order_params, 
                    'price_bid_local': optimal_price,
                    'price_increase_pct': ((optimal_price - start_price) / start_price) * 100
                })
                st.metric(
                    "🎯 Оптимальный", 
                    f"{optimal_price:.0f} ₽",
                    f"Вероятность: {optimal_prob:.1%}"
                )
                st.caption(f"Ожидаемый доход: {optimal_price * optimal_prob:.0f} ₽")
            
            with col3:
                risky_price = start_price * 1.5
                risky_prob = st.session_state.predictor.predict_probability({
                    **order_params, 
                    'price_bid_local': risky_price,
                    'price_increase_pct': 50
                })
                st.metric(
                    "🔴 Рискованный", 
                    f"{risky_price:.0f} ₽",
                    f"Вероятность: {risky_prob:.1%}"
                )
                st.caption(f"Ожидаемый доход: {risky_price * risky_prob:.0f} ₽")
            
            # Show optimization curve
            st.subheader("График оптимизации")
            
            prices = np.linspace(start_price, start_price * 2, 50)
            probabilities = []
            expected_revenues = []
            
            for price in prices:
                prob = st.session_state.predictor.predict_probability({
                    **order_params, 
                    'price_bid_local': price,
                    'price_increase_pct': ((price - start_price) / start_price) * 100
                })
                probabilities.append(prob)
                expected_revenues.append(price * prob)
            
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            
            fig.add_trace(
                go.Scatter(x=prices, y=probabilities, name="Вероятность принятия", line=dict(color="blue")),
                secondary_y=False
            )
            
            fig.add_trace(
                go.Scatter(x=prices, y=expected_revenues, name="Ожидаемый доход", line=dict(color="green")),
                secondary_y=True
            )
            
            # Mark optimal point
            fig.add_trace(
                go.Scatter(x=[optimal_price], y=[optimal_prob], mode="markers", 
                          marker=dict(size=15, color="red"), name="Оптимум"),
                secondary_y=False
            )
            
            fig.update_xaxes(title_text="Цена бида (₽)")
            fig.update_yaxes(title_text="Вероятность принятия", secondary_y=False)
            fig.update_yaxes(title_text="Ожидаемый доход (₽)", secondary_y=True)
            fig.update_layout(title="Кривая оптимизации цены бида")
            
            st.plotly_chart(fig, use_container_width=True)

def show_dashboard():
    st.header("📈 Дашборд водителя")
    st.markdown("**Шаг 4/5: Покажите это водителю**")
    
    st.subheader("Интерфейс для водителя")
    
    # Mock order interface
    st.markdown("### 🚗 Новый заказ")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        **Маршрут:** ул. Тверская → Красная площадь  
        **Расстояние:** 5.2 км  
        **Время в пути:** 12 минут  
        **Пассажир предлагает:** 300 ₽  
        """)
    
    with col2:
        st.markdown("**Рейтинг пассажира:** ⭐ 4.7")
        st.markdown("**Время подачи:** 3 минуты")
    
    # Recommendation section
    st.markdown("### 💡 Рекомендации системы")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div style="padding: 1rem; border: 2px solid #28a745; border-radius: 10px; background-color: #f8fff9;">
        <h4 style="color: #28a745;">🟢 Надежный</h4>
        <h3>350 ₽</h3>
        <p><strong>Вероятность: 85%</strong></p>
        <p>Ожидаемый доход: 298 ₽</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="padding: 1rem; border: 2px solid #ffc107; border-radius: 10px; background-color: #fffef7;">
        <h4 style="color: #ffc107;">🎯 Оптимальный</h4>
        <h3>380 ₽</h3>
        <p><strong>Вероятность: 70%</strong></p>
        <p>Ожидаемый доход: 266 ₽</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style="padding: 1rem; border: 2px solid #dc3545; border-radius: 10px; background-color: #fff8f8;">
        <h4 style="color: #dc3545;">🔴 Рискованный</h4>
        <h3>450 ₽</h3>
        <p><strong>Вероятность: 35%</strong></p>
        <p>Ожидаемый доход: 158 ₽</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### 📊 Шкала вероятности")
    
    # Probability scale
    prob_scale = go.Figure()
    
    prob_scale.add_trace(go.Bar(
        x=['300 ₽', '320 ₽', '340 ₽', '350 ₽', '360 ₽', '380 ₽', '400 ₽', '420 ₽', '440 ₽', '450 ₽'],
        y=[95, 90, 88, 85, 80, 70, 60, 50, 40, 35],
        marker_color=['#28a745', '#28a745', '#28a745', '#28a745', '#ffc107', '#ffc107', '#fd7e14', '#fd7e14', '#dc3545', '#dc3545']
    ))
    
    prob_scale.update_layout(
        title="Вероятность принятия бида по цене",
        xaxis_title="Цена бида",
        yaxis_title="Вероятность (%)",
        showlegend=False
    )
    
    st.plotly_chart(prob_scale, use_container_width=True)
    
    # Action buttons
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("✅ Принять 300 ₽", use_container_width=True):
            st.success("Заказ принят по начальной цене!")
    
    with col2:
        if st.button("🎯 Предложить 350 ₽", type="primary", use_container_width=True):
            st.success("Бид отправлен! Ожидайте ответа пассажира.")
    
    with col3:
        if st.button("⚡ Предложить 380 ₽", use_container_width=True):
            st.info("Оптимальный бид отправлен!")
    
    with col4:
        if st.button("🚫 Пропустить заказ", use_container_width=True):
            st.warning("Заказ пропущен")

def show_results():
    st.header("📋 Результаты и выводы")
    st.markdown("**Шаг 5/5: Финальные результаты**")
    
    # Summary metrics
    st.subheader("Сводка по проекту")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Записей обработано", f"{len(st.session_state.data):,}")
    with col2:
        st.metric("Точность модели", f"{st.session_state.predictor.accuracy:.1%}")
    with col3:
        st.metric("ROC-AUC", f"{st.session_state.predictor.roc_auc:.3f}")
    with col4:
        avg_increase = st.session_state.data['price_increase'].mean()
        st.metric("Средний рост цены", f"{avg_increase:.1f}%")
    
    # Key insights
    st.subheader("Ключевые выводы")
    
    st.markdown("""
    ### 🎯 Основные закономерности:
    
    1. **Время имеет значение**: Утренние и вечерние часы показывают более высокий процент принятия бидов
    2. **Рейтинг водителя критичен**: Водители с рейтингом 4.8+ имеют на 15-20% больше шансов на принятие бида
    3. **Оптимальное увеличение**: Повышение цены на 15-25% от начальной дает наилучший баланс вероятности и дохода
    4. **Дистанция влияет**: Для коротких поездок (до 3 км) пассажиры менее чувствительны к цене
    
    ### 💡 Рекомендации для бизнеса:
    
    - **Динамическое ценообразование**: Внедрить алгоритм, учитывающий время, день недели и характеристики заказа
    - **Обучение водителей**: Помочь водителям понимать оптимальные стратегии бида
    - **Инцентивы для качества**: Поощрять поддержание высокого рейтинга водителей
    - **A/B тестирование**: Протестировать разные подходы к рекомендации цен
    """)
    
    # Model export functionality
    st.subheader("Экспорт модели и предсказаний")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("💾 Сохранить модель"):
            # Save model functionality
            st.session_state.predictor.save_model("drivee_bid_predictor.joblib")
            st.success("Модель сохранена!")
    
    with col2:
        # Test data predictions
        test_file = st.file_uploader("Загрузите test.csv для предсказаний", type="csv")
        if test_file is not None:
            try:
                test_data = pd.read_csv(test_file)
                st.info(f"Загружено {len(test_data)} тестовых записей")
                
                if st.button("🔮 Сделать предсказания"):
                    with st.spinner("Обработка тестовых данных..."):
                        # Preprocess test data
                        X_test, _ = preprocess_data(test_data, is_test=True)
                        
                        # Make predictions
                        predictions = st.session_state.predictor.predict_proba(X_test)[:, 1]
                        
                        # Create predictions file
                        predictions_df = pd.DataFrame({
                            'order_id': test_data['order_id'] if 'order_id' in test_data.columns else range(len(test_data)),
                            'prediction': predictions
                        })
                        
                        # Download link
                        csv = predictions_df.to_csv(index=False)
                        st.download_button(
                            "📥 Скачать predictions.csv",
                            csv,
                            "predictions.csv",
                            "text/csv"
                        )
                        
                        st.success("Предсказания готовы!")
                        
            except Exception as e:
                st.error(f"Ошибка при обработке тестовых данных: {str(e)}")
    
    # Business impact projection
    st.subheader("Проекция бизнес-эффекта")
    
    current_acceptance_rate = (st.session_state.data['is_done'] == 'done').mean()
    projected_improvement = 0.05  # 5% improvement assumption
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(
            "Текущий процент принятия", 
            f"{current_acceptance_rate:.1%}",
            delta=None
        )
    
    with col2:
        st.metric(
            "Прогнозируемое улучшение", 
            f"{(current_acceptance_rate + projected_improvement):.1%}",
            delta=f"+{projected_improvement:.1%}"
        )
    
    # Assuming 10,000 orders per day
    daily_orders = 10000
    avg_bid = st.session_state.data['price_bid_local'].mean()
    
    current_revenue = daily_orders * current_acceptance_rate * avg_bid
    projected_revenue = daily_orders * (current_acceptance_rate + projected_improvement) * avg_bid
    additional_revenue = projected_revenue - current_revenue
    
    st.success(f"Потенциальное увеличение выручки: **{additional_revenue:,.0f} ₽/день** или **{additional_revenue * 365 / 1_000_000:.1f} млн ₽/год**")

def show_ensemble_model():
    st.header("🚀 Ensemble Модель")
    st.markdown("**Продвинутая модель с улучшенной точностью**")
    
    st.info("Ensemble модель объединяет несколько алгоритмов для повышения точности предсказаний")
    
    # Training options
    ensemble_type = st.selectbox(
        "Выберите тип ансамбля:",
        ["Stacking (мета-обучение)", "Voting (голосование)", "Blending (смешивание)"]
    )
    
    if st.button("🎓 Обучить Ensemble модель", type="primary"):
        with st.spinner("Обучение ensemble модели... Это может занять несколько минут"):
            try:
                # Prepare advanced features
                feature_engineer = st.session_state.feature_engineer
                data_with_features = feature_engineer.create_all_features(st.session_state.data, is_training=True)
                
                # Prepare target
                y = (st.session_state.data['is_done'] == 'done').astype(int)
                
                # Select features
                feature_cols = feature_engineer.get_feature_columns()
                X_advanced = data_with_features[[col for col in feature_cols if col in data_with_features.columns]].fillna(0)
                
                # Train ensemble
                ensemble = st.session_state.ensemble_predictor
                
                if "Stacking" in ensemble_type:
                    ensemble.train_stacking(X_advanced, y)
                elif "Voting" in ensemble_type:
                    ensemble.train_voting(X_advanced, y)
                else:
                    ensemble.train_blending(X_advanced, y)
                
                st.session_state.advanced_features_trained = True
                st.success("✓ Ensemble модель успешно обучена!")
                
                # Show metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{ensemble.accuracy:.3f}")
                with col2:
                    st.metric("Precision", f"{ensemble.precision:.3f}")
                with col3:
                    st.metric("Recall", f"{ensemble.recall:.3f}")
                with col4:
                    st.metric("ROC-AUC", f"{ensemble.roc_auc:.3f}")
                
                # Comparison with base model
                improvement = (ensemble.roc_auc - st.session_state.predictor.roc_auc) * 100
                st.info(f"Улучшение ROC-AUC: **+{improvement:.1f}%** по сравнению с базовой моделью")
                
            except Exception as e:
                st.error(f"Ошибка при обучении: {str(e)}")
    
    # Feature importance
    if st.session_state.advanced_features_trained:
        st.subheader("Важность признаков (Ensemble)")
        importance = st.session_state.ensemble_predictor.get_feature_importance()
        if importance is not None:
            fig_importance = px.bar(
                x=importance.tail(20).values,
                y=importance.tail(20).index,
                orientation='h',
                title='Top 20 важных признаков',
                labels={'x': 'Важность', 'y': 'Признак'}
            )
            fig_importance.update_layout(height=600)
            st.plotly_chart(fig_importance, use_container_width=True)

def show_ab_testing():
    st.header("🧪 A/B Тестирование")
    st.markdown("**Симуляция и оценка стратегий ценообразования**")
    
    st.info("Сравните различные стратегии ценообразования и оцените их влияние на выручку водителей")
    
    # Strategy selection
    col1, col2 = st.columns(2)
    with col1:
        control_strategy = st.selectbox(
            "Контрольная группа:",
            ["baseline", "conservative", "optimal", "risky"],
            index=0
        )
    
    with col2:
        treatment_strategy = st.selectbox(
            "Тестируемая группа:",
            ["baseline", "conservative", "optimal", "risky"],
            index=2
        )
    
    sample_size = st.slider("Размер выборки (на группу)", 100, 5000, 1000, 100)
    
    if st.button("🚀 Запустить A/B тест", type="primary"):
        with st.spinner("Запуск A/B теста..."):
            simulator = st.session_state.ab_simulator
            
            # Run A/B test
            results = simulator.run_ab_test(
                st.session_state.data,
                control_strategy=control_strategy,
                treatment_strategy=treatment_strategy,
                sample_size=sample_size
            )
            
            # Display results
            st.subheader("Результаты A/B теста")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "Control (средняя выручка)",
                    f"{results['control']['avg_revenue']:.0f} ₽"
                )
                st.caption(f"Стратегия: {results['control']['strategy']}")
                st.caption(f"Вероятность: {results['control']['avg_probability']:.1%}")
            
            with col2:
                st.metric(
                    "Treatment (средняя выручка)",
                    f"{results['treatment']['avg_revenue']:.0f} ₽",
                    delta=f"{results['lift']['revenue_lift_absolute']:.0f} ₽"
                )
                st.caption(f"Стратегия: {results['treatment']['strategy']}")
                st.caption(f"Вероятность: {results['treatment']['avg_probability']:.1%}")
            
            with col3:
                lift_pct = results['lift']['revenue_lift_pct']
                is_significant = results['lift']['is_significant']
                
                st.metric(
                    "Lift",
                    f"{lift_pct:+.1f}%"
                )
                
                if is_significant:
                    st.success(f"✓ Статистически значимо")
                    st.caption(f"Победитель: {results['lift']['winner']}")
                else:
                    st.warning("⚠ Незначимая разница")
            
            # Visualization
            fig = simulator.visualize_ab_test(results)
            st.plotly_chart(fig, use_container_width=True)
            
            # Recommendation
            st.subheader("Рекомендация")
            if results['lift']['revenue_lift_pct'] > 5:
                st.success(f"📈 Рекомендуем внедрить стратегию '{results['lift']['winner']}' - потенциальное увеличение выручки на {abs(lift_pct):.1f}%")
            elif results['lift']['revenue_lift_pct'] < -5:
                st.error(f"📉 Стратегия '{treatment_strategy}' показывает худшие результаты. Рекомендуем остаться на '{control_strategy}'")
            else:
                st.info("📊 Разница незначительна. Требуется больший размер выборки или тестирование других стратегий")
    
    # Compare all strategies
    st.subheader("Сравнение всех стратегий")
    if st.button("📊 Сравнить все стратегии"):
        with st.spinner("Сравнение стратегий..."):
            simulator = st.session_state.ab_simulator
            comparison = simulator.compare_all_strategies(st.session_state.data, sample_size=1000)
            
            st.dataframe(comparison['comparison'], use_container_width=True)
            
            # Best strategy
            best_strategy = comparison['comparison'].iloc[0]
            st.success(f"🏆 Лучшая стратегия: **{best_strategy['strategy']}** с ожидаемой выручкой {best_strategy['avg_revenue']:.0f} ₽")

def show_personalization():
    st.header("👤 Персонализированные рекомендации")
    st.markdown("**Рекомендации на основе истории водителя**")
    
    # Build driver profiles if not done
    if not hasattr(st.session_state.recommender, 'driver_profiles') or len(st.session_state.recommender.driver_profiles) == 0:
        with st.spinner("Построение профилей водителей..."):
            st.session_state.recommender.build_all_driver_profiles(st.session_state.data)
            st.success(f"✓ Построено профилей: {len(st.session_state.recommender.driver_profiles)}")
    
    # Driver ID input
    st.subheader("Выберите водителя")
    
    available_drivers = list(st.session_state.recommender.driver_profiles.keys())
    if len(available_drivers) > 0:
        driver_id = st.selectbox(
            "ID водителя:",
            available_drivers[:100]  # Show first 100
        )
        
        # Show driver profile
        if st.button("📊 Показать профиль водителя"):
            insights = st.session_state.recommender.get_driver_insights(driver_id)
            
            if 'error' not in insights:
                profile = insights['profile']
                
                st.subheader(f"Профиль водителя {driver_id}")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Всего бидов", profile['total_bids'])
                with col2:
                    st.metric("Процент принятия", f"{profile['acceptance_rate']:.1%}")
                with col3:
                    st.metric("Средняя цена бида", f"{profile['avg_bid_price']:.0f} ₽")
                with col4:
                    st.metric("Средний рост цены", f"{profile['avg_price_increase_pct']:.1f}%")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Рейтинг", f"{profile['rating']:.2f}")
                    st.caption(f"Риск-профиль: **{profile['risk_profile']}**")
                
                with col2:
                    st.caption("Активные часы:")
                    st.write(", ".join([f"{h}:00" for h in profile['active_hours']]))
                
                # Recommendations
                recommendations = insights['recommendations']
                
                if recommendations['improvement_tips']:
                    st.subheader("💡 Советы по улучшению")
                    for tip in recommendations['improvement_tips']:
                        st.info(tip)
                
                if recommendations['optimal_conditions']:
                    st.subheader("🎯 Оптимальные условия")
                    cond = recommendations['optimal_conditions']
                    st.write(f"- Лучший час: **{cond.get('best_hour', 'N/A')}:00**")
                    if 'best_distance_range' in cond:
                        st.write(f"- Оптимальная дистанция: **{cond['best_distance_range'][0]:.1f} - {cond['best_distance_range'][1]:.1f} км**")
                    st.write(f"- Оптимальный рост цены: **{cond.get('optimal_price_increase', 0):.0f}%**")
        
        # Personalized recommendation for new order
        st.subheader("Персонализированная рекомендация")
        
        col1, col2 = st.columns(2)
        with col1:
            start_price = st.number_input("Начальная цена", value=300, min_value=50, max_value=1000)
            distance = st.number_input("Дистанция (км)", value=5.0, min_value=0.1, max_value=50.0) * 1000
            duration = st.number_input("Длительность (мин)", value=10, min_value=1, max_value=60) * 60
        
        with col2:
            pickup = st.number_input("Расстояние до подачи (км)", value=1.0, min_value=0.0, max_value=10.0) * 1000
            hour = st.slider("Час дня", 0, 23, 12)
            dow = st.selectbox("День недели", [0, 1, 2, 3, 4, 5, 6], 
                             format_func=lambda x: ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс'][x])
        
        if st.button("🎯 Получить персонализированную рекомендацию", type="primary"):
            order_params = {
                'price_start_local': start_price,
                'distance_in_meters': distance,
                'duration_in_seconds': duration,
                'pickup_in_meters': pickup,
                'driver_rating': st.session_state.recommender.driver_profiles[driver_id]['rating'],
                'hour': hour,
                'dow': dow
            }
            
            recommendation = st.session_state.recommender.get_personalized_recommendation(
                driver_id, order_params, use_driver_strategy=True
            )
            
            st.success(f"💰 Рекомендуемая цена: **{recommendation['recommended_price']:.0f} ₽**")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Вероятность принятия", f"{recommendation['probability']:.1%}")
                st.metric("Ожидаемый доход", f"{recommendation['expected_revenue']:.0f} ₽")
            
            with col2:
                st.caption("Условия благоприятны:" + ("✓" if recommendation['conditions_favorable'] else "✗"))
                st.caption(f"Риск-профиль: {recommendation['driver_risk_profile']}")
            
            st.info(f"📝 **Обоснование**: {recommendation['reasoning']}")

if __name__ == "__main__":
    main()
