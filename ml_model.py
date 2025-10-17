import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import warnings
warnings.filterwarnings('ignore')

class BidPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.accuracy = None
        self.precision = None
        self.recall = None
        self.roc_auc = None
        self.roc_curve_data = None
        
    def prepare_features(self, data, is_test=False):
        """Prepares features for model training/prediction"""
        features = data.copy()
        
        # Time features
        if 'order_timestamp' in features.columns:
            features['order_timestamp'] = pd.to_datetime(features['order_timestamp'])
            features['hour'] = features['order_timestamp'].dt.hour
            features['dow'] = features['order_timestamp'].dt.dayofweek
            features['month'] = features['order_timestamp'].dt.month
        
        # Price features
        features['price_increase'] = features['price_bid_local'] - features['price_start_local']
        features['price_increase_pct'] = (features['price_increase'] / features['price_start_local']) * 100
        features['price_ratio'] = features['price_bid_local'] / features['price_start_local']
        
        # Distance features
        features['distance_km'] = features['distance_in_meters'] / 1000
        features['pickup_km'] = features['pickup_in_meters'] / 1000
        features['duration_min'] = features['duration_in_seconds'] / 60
        
        # Speed features
        features['avg_speed'] = np.where(features['duration_in_seconds'] > 0, 
                                       features['distance_in_meters'] / features['duration_in_seconds'], 0)
        
        # Response time (if available)
        if 'tender_timestamp' in features.columns:
            features['tender_timestamp'] = pd.to_datetime(features['tender_timestamp'])
            features['response_time_sec'] = (features['tender_timestamp'] - features['order_timestamp']).dt.total_seconds()
        else:
            features['response_time_sec'] = 0
        
        # Categorical encoding
        categorical_cols = ['carname', 'carmodel', 'platform']
        for col in categorical_cols:
            if col in features.columns:
                if not is_test:
                    # Fit encoder during training
                    le = LabelEncoder()
                    features[f'{col}_encoded'] = le.fit_transform(features[col].fillna('unknown'))
                    self.label_encoders[col] = le
                else:
                    # Use fitted encoder for prediction
                    if col in self.label_encoders:
                        le = self.label_encoders[col]
                        # Handle unseen categories
                        def safe_transform(x):
                            try:
                                return le.transform([x])[0]
                            except ValueError:
                                return le.transform(['unknown'])[0]
                        
                        features[f'{col}_encoded'] = features[col].fillna('unknown').apply(safe_transform)
                    else:
                        features[f'{col}_encoded'] = 0
        
        # Select final features
        feature_cols = [
            'price_start_local', 'price_bid_local', 'price_increase_pct', 'price_ratio',
            'distance_km', 'pickup_km', 'duration_min', 'avg_speed',
            'driver_rating', 'hour', 'dow', 'month', 'response_time_sec'
        ]
        
        # Add encoded categorical features
        for col in categorical_cols:
            if f'{col}_encoded' in features.columns:
                feature_cols.append(f'{col}_encoded')
        
        # Filter existing columns
        feature_cols = [col for col in feature_cols if col in features.columns]
        
        return features[feature_cols].fillna(0)
    
    def train(self, X, y):
        """Trains the bid prediction model"""
        # Prepare features
        X_processed = self.prepare_features(X)
        self.feature_names = X_processed.columns.tolist()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Try different models and select the best one
        models = {
            'random_forest': RandomForestClassifier(
                n_estimators=100, 
                max_depth=10, 
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            ),
            'logistic_regression': LogisticRegression(
                random_state=42,
                max_iter=1000
            )
        }
        
        best_score = 0
        best_model = None
        best_model_name = None
        
        for name, model in models.items():
            if name == 'logistic_regression':
                # Use scaled features for logistic regression
                model.fit(X_train_scaled, y_train)
                score = model.score(X_test_scaled, y_test)
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            else:
                # Use raw features for tree-based models
                model.fit(X_train, y_train)
                score = model.score(X_test, y_test)
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            if score > best_score:
                best_score = score
                best_model = model
                best_model_name = name
        
        self.model = best_model
        self.best_model_name = best_model_name
        
        # Calculate metrics on test set
        if best_model_name == 'logistic_regression':
            y_pred = best_model.predict(X_test_scaled)
            y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
        else:
            y_pred = best_model.predict(X_test)
            y_pred_proba = best_model.predict_proba(X_test)[:, 1]
        
        self.accuracy = accuracy_score(y_test, y_pred)
        self.precision = precision_score(y_test, y_pred)
        self.recall = recall_score(y_test, y_pred)
        self.roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Store ROC curve data
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        self.roc_curve_data = {'fpr': fpr, 'tpr': tpr}
        
        print(f"Best model: {best_model_name}")
        print(f"Accuracy: {self.accuracy:.3f}")
        print(f"ROC-AUC: {self.roc_auc:.3f}")
        
        return self
    
    def predict_probability(self, sample_data):
        """Predicts probability for a single sample"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # Convert single sample to DataFrame
        if isinstance(sample_data, dict):
            df = pd.DataFrame([sample_data])
        else:
            df = sample_data.copy()
        
        # Prepare features
        X_processed = self.prepare_features(df, is_test=True)
        
        # Ensure all required features are present
        for feature in self.feature_names:
            if feature not in X_processed.columns:
                X_processed[feature] = 0
        
        # Reorder columns to match training
        X_processed = X_processed[self.feature_names]
        
        # Scale if using logistic regression
        if self.best_model_name == 'logistic_regression':
            X_processed = self.scaler.transform(X_processed)
        
        # Predict probability
        probability = self.model.predict_proba(X_processed)[0, 1]
        return probability
    
    def predict_proba(self, X):
        """Predicts probabilities for multiple samples"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # Prepare features
        X_processed = self.prepare_features(X, is_test=True)
        
        # Ensure all required features are present
        for feature in self.feature_names:
            if feature not in X_processed.columns:
                X_processed[feature] = 0
        
        # Reorder columns to match training
        X_processed = X_processed[self.feature_names]
        
        # Scale if using logistic regression
        if self.best_model_name == 'logistic_regression':
            X_processed = self.scaler.transform(X_processed)
        
        return self.model.predict_proba(X_processed)
    
    def get_feature_importance(self):
        """Returns feature importance if available"""
        if self.model is None:
            return None
        
        if hasattr(self.model, 'feature_importances_'):
            importance = pd.Series(
                self.model.feature_importances_,
                index=self.feature_names
            ).sort_values(ascending=True)
            return importance
        elif hasattr(self.model, 'coef_'):
            # For logistic regression, use absolute coefficients
            importance = pd.Series(
                np.abs(self.model.coef_[0]),
                index=self.feature_names
            ).sort_values(ascending=True)
            return importance
        else:
            return None
    
    def get_roc_curve(self):
        """Returns ROC curve data"""
        return self.roc_curve_data
    
    def save_model(self, filename):
        """Saves the trained model"""
        if self.model is None:
            raise ValueError("No model to save")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'best_model_name': self.best_model_name,
            'metrics': {
                'accuracy': self.accuracy,
                'precision': self.precision,
                'recall': self.recall,
                'roc_auc': self.roc_auc
            }
        }
        
        joblib.dump(model_data, filename)
        return filename
    
    def load_model(self, filename):
        """Loads a saved model"""
        model_data = joblib.load(filename)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoders = model_data['label_encoders']
        self.feature_names = model_data['feature_names']
        self.best_model_name = model_data['best_model_name']
        
        metrics = model_data['metrics']
        self.accuracy = metrics['accuracy']
        self.precision = metrics['precision']
        self.recall = metrics['recall']
        self.roc_auc = metrics['roc_auc']
        
        return self
