# Drivee Smart Assistant

## Overview

Drivee Smart Assistant is a machine learning-powered pricing recommendation system for ride-sharing drivers. The application helps drivers optimize their bid prices to maximize both acceptance rates and revenue. The system analyzes historical order data to predict passenger acceptance probability and recommends optimal pricing strategies.

The platform features:
- ML-based bid acceptance prediction
- Price optimization algorithms
- Personalized driver recommendations
- A/B testing simulation capabilities
- Interactive web dashboard (Streamlit)
- REST API for mobile integration

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture

**Web Dashboard (Streamlit)**
- Multi-page application with sidebar navigation
- Real-time data visualization using Plotly and Matplotlib
- Interactive calculators and prediction tools
- Session state management for data persistence
- Pages: Data Analysis, ML Model, Price Calculator, Dashboard, Ensemble Model, A/B Testing, Personalization, Results

**API Layer**
- RESTful API built with Flask
- CORS enabled for mobile app integration
- Health check and prediction endpoints
- JSON-based request/response format

### Backend Architecture

**Machine Learning Pipeline**
- **BidPredictor**: Base ML model using Random Forest, Gradient Boosting, and Logistic Regression
- **EnsemblePredictor**: Stacking ensemble combining multiple base models with meta-learner
- **AdvancedFeatureEngineer**: Creates interaction features and time-based categorizations
- Feature engineering includes: price ratios, distance metrics, time features, speed calculations, and interaction terms

**Optimization Engine**
- **PriceOptimizer**: Uses scipy optimization to find revenue-maximizing prices
- Calculates expected revenue as `price × probability_of_acceptance`
- Supports configurable min/max price multipliers

**Personalization System**
- **PersonalizedRecommender**: Builds driver-specific profiles from historical data
- Tracks metrics: acceptance rate, average bid prices, risk profile, active hours
- Provides tailored recommendations based on driver behavior patterns

**A/B Testing Framework**
- **ABTestingSimulator**: Simulates different pricing strategies (baseline, conservative, optimal, risky)
- Evaluates strategy performance on historical data
- Generates comparative metrics and visualizations

### Data Processing

**Data Flow**
1. Raw CSV data loaded via `utils.load_data()`
2. Preprocessing in `DataAnalyzer` and model-specific preparers
3. Feature engineering creates derived metrics (price increases, distance conversions, time features)
4. StandardScaler normalization for ML models
5. Predictions and optimizations returned to frontend/API

**Key Features Generated**
- Price features: increase %, ratio, absolute increase
- Distance features: km conversions, pickup distance
- Time features: hour, day of week, month, rush hour indicators
- Speed metrics: average speed calculations
- Interaction features: cross-products of key variables

**Data Validation**
- Required columns verification
- Timestamp parsing and validation
- Missing column warnings
- Alternative file path resolution

### Model Architecture

**Training Pipeline**
- Train/test split with stratification
- Cross-validation for model evaluation
- Grid search for hyperparameter tuning (optional)
- Metric tracking: accuracy, precision, recall, ROC-AUC

**Prediction Flow**
1. Input order parameters
2. Feature preparation and scaling
3. Model prediction (probability or binary)
4. Result formatting and return

**Ensemble Strategy**
- Base models: Random Forest, Gradient Boosting, Logistic Regression
- Stacking approach with Logistic Regression meta-learner
- K-fold validation during ensemble training
- Weighted voting considerations

## External Dependencies

### Third-Party Libraries

**Data Processing**
- pandas: Data manipulation and CSV handling
- numpy: Numerical computations

**Machine Learning**
- scikit-learn: ML models, preprocessing, evaluation metrics
- scipy: Optimization algorithms (minimize_scalar)
- joblib: Model serialization

**Web Framework**
- Flask: REST API server
- flask-cors: Cross-origin resource sharing
- Streamlit: Interactive web dashboard

**Visualization**
- plotly: Interactive charts and graphs
- matplotlib: Static plots
- seaborn: Statistical visualizations

**Utilities**
- datetime: Timestamp processing
- warnings: Error suppression

### Data Sources

**Training Data**
- CSV file: `train_1760716311906.csv`
- Located in `attached_assets/` directory
- Contains historical order data with fields:
  - Order metadata: order_id, timestamps
  - Pricing: price_start_local, price_bid_local
  - Trip details: distance_in_meters, duration_in_seconds, pickup_in_meters
  - Driver info: driver_id, driver_rating
  - Outcome: is_done (acceptance status)

### API Integrations

**Mobile App Integration**
- REST endpoints at `/api/v1/`
- No authentication (development mode)
- Endpoints:
  - `GET /health`: System health check
  - `POST /api/v1/predict`: Bid probability prediction

**Future Considerations**
- Database integration for persistent storage (currently file-based)
- Authentication/authorization system
- Real-time data streaming capabilities
- Driver and passenger mobile app connections