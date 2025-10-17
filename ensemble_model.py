import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import joblib
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

class EnsemblePredictor:
    """Ensemble model using stacking and blending for improved accuracy"""
    
    def __init__(self):
        self.ensemble_model = None
        self.base_models = {}
        self.meta_model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.accuracy = None
        self.precision = None
        self.recall = None
        self.roc_auc = None
        self.roc_curve_data = None
        
    def create_base_models(self) -> List[Tuple[str, object]]:
        """Creates base models for ensemble"""
        base_models = [
            ('rf', RandomForestClassifier(
                n_estimators=150,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )),
            ('gb', GradientBoostingClassifier(
                n_estimators=150,
                max_depth=7,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42
            )),
            ('lr', LogisticRegression(
                C=1.0,
                random_state=42,
                max_iter=1000,
                solver='lbfgs'
            ))
        ]
        return base_models
    
    def train_stacking(self, X: pd.DataFrame, y: pd.Series) -> 'EnsemblePredictor':
        """Trains stacking ensemble model"""
        self.feature_names = X.columns.tolist()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Create base models
        base_models = self.create_base_models()
        
        # Create meta-learner
        meta_model = LogisticRegression(random_state=42, max_iter=1000)
        
        # Create stacking classifier
        self.ensemble_model = StackingClassifier(
            estimators=base_models,
            final_estimator=meta_model,
            cv=5,
            n_jobs=-1
        )
        
        # Fit the model
        self.ensemble_model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.ensemble_model.predict(X_test)
        y_pred_proba = self.ensemble_model.predict_proba(X_test)[:, 1]
        
        self.accuracy = accuracy_score(y_test, y_pred)
        self.precision = precision_score(y_test, y_pred)
        self.recall = recall_score(y_test, y_pred)
        self.roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Store ROC curve data
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        self.roc_curve_data = {'fpr': fpr, 'tpr': tpr}
        
        print(f"Stacking Ensemble Performance:")
        print(f"Accuracy: {self.accuracy:.3f}")
        print(f"Precision: {self.precision:.3f}")
        print(f"Recall: {self.recall:.3f}")
        print(f"ROC-AUC: {self.roc_auc:.3f}")
        
        return self
    
    def train_voting(self, X: pd.DataFrame, y: pd.Series) -> 'EnsemblePredictor':
        """Trains voting ensemble model"""
        self.feature_names = X.columns.tolist()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Create base models
        base_models = self.create_base_models()
        
        # Create voting classifier (soft voting for probability)
        self.ensemble_model = VotingClassifier(
            estimators=base_models,
            voting='soft',
            n_jobs=-1
        )
        
        # Fit the model
        self.ensemble_model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.ensemble_model.predict(X_test)
        y_pred_proba = self.ensemble_model.predict_proba(X_test)[:, 1]
        
        self.accuracy = accuracy_score(y_test, y_pred)
        self.precision = precision_score(y_test, y_pred)
        self.recall = recall_score(y_test, y_pred)
        self.roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Store ROC curve data
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        self.roc_curve_data = {'fpr': fpr, 'tpr': tpr}
        
        print(f"Voting Ensemble Performance:")
        print(f"Accuracy: {self.accuracy:.3f}")
        print(f"Precision: {self.precision:.3f}")
        print(f"Recall: {self.recall:.3f}")
        print(f"ROC-AUC: {self.roc_auc:.3f}")
        
        return self
    
    def train_blending(self, X: pd.DataFrame, y: pd.Series) -> 'EnsemblePredictor':
        """Trains blending ensemble (train base models, then blend predictions)"""
        self.feature_names = X.columns.tolist()
        
        # Split into train, validation, and test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
        )
        
        # Train base models and get predictions
        base_models = self.create_base_models()
        val_predictions = []
        test_predictions = []
        
        for name, model in base_models:
            # Train model
            model.fit(X_train, y_train)
            self.base_models[name] = model
            
            # Get validation predictions
            val_pred = model.predict_proba(X_val)[:, 1].reshape(-1, 1)
            val_predictions.append(val_pred)
            
            # Get test predictions
            test_pred = model.predict_proba(X_test)[:, 1].reshape(-1, 1)
            test_predictions.append(test_pred)
        
        # Combine predictions
        X_val_meta = np.hstack(val_predictions)
        X_test_meta = np.hstack(test_predictions)
        
        # Train meta-learner
        self.meta_model = LogisticRegression(random_state=42, max_iter=1000)
        self.meta_model.fit(X_val_meta, y_val)
        
        # Evaluate
        y_pred = self.meta_model.predict(X_test_meta)
        y_pred_proba = self.meta_model.predict_proba(X_test_meta)[:, 1]
        
        self.accuracy = accuracy_score(y_test, y_pred)
        self.precision = precision_score(y_test, y_pred)
        self.recall = recall_score(y_test, y_pred)
        self.roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Store ROC curve data
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        self.roc_curve_data = {'fpr': fpr, 'tpr': tpr}
        
        print(f"Blending Ensemble Performance:")
        print(f"Accuracy: {self.accuracy:.3f}")
        print(f"Precision: {self.precision:.3f}")
        print(f"Recall: {self.recall:.3f}")
        print(f"ROC-AUC: {self.roc_auc:.3f}")
        
        return self
    
    def predict_probability(self, X: pd.DataFrame) -> np.ndarray:
        """Predicts probability for samples"""
        if self.ensemble_model is not None:
            # Use stacking or voting ensemble
            return self.ensemble_model.predict_proba(X)[:, 1]
        elif self.meta_model is not None:
            # Use blending ensemble
            base_predictions = []
            for name, model in self.base_models.items():
                pred = model.predict_proba(X)[:, 1].reshape(-1, 1)
                base_predictions.append(pred)
            
            X_meta = np.hstack(base_predictions)
            return self.meta_model.predict_proba(X_meta)[:, 1]
        else:
            raise ValueError("No model has been trained")
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Returns aggregated feature importance from base models"""
        if not self.base_models and hasattr(self.ensemble_model, 'estimators_'):
            # Extract base models from ensemble
            for estimator in self.ensemble_model.estimators_:
                if hasattr(estimator, 'feature_importances_'):
                    return pd.Series(
                        estimator.feature_importances_,
                        index=self.feature_names
                    ).sort_values(ascending=True)
        
        # Average importance across base models
        importances = []
        for name, model in self.base_models.items():
            if hasattr(model, 'feature_importances_'):
                importances.append(model.feature_importances_)
        
        if importances:
            avg_importance = np.mean(importances, axis=0)
            return pd.Series(avg_importance, index=self.feature_names).sort_values(ascending=True)
        
        return None
    
    def get_roc_curve(self) -> Dict:
        """Returns ROC curve data"""
        return self.roc_curve_data
    
    def save_model(self, filename: str):
        """Saves the ensemble model"""
        model_data = {
            'ensemble_model': self.ensemble_model,
            'base_models': self.base_models,
            'meta_model': self.meta_model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'metrics': {
                'accuracy': self.accuracy,
                'precision': self.precision,
                'recall': self.recall,
                'roc_auc': self.roc_auc
            }
        }
        joblib.dump(model_data, filename)
        print(f"Model saved to {filename}")
        return filename
    
    def load_model(self, filename: str):
        """Loads a saved ensemble model"""
        model_data = joblib.load(filename)
        
        self.ensemble_model = model_data.get('ensemble_model')
        self.base_models = model_data.get('base_models', {})
        self.meta_model = model_data.get('meta_model')
        self.scaler = model_data.get('scaler')
        self.feature_names = model_data.get('feature_names')
        
        metrics = model_data.get('metrics', {})
        self.accuracy = metrics.get('accuracy')
        self.precision = metrics.get('precision')
        self.recall = metrics.get('recall')
        self.roc_auc = metrics.get('roc_auc')
        
        return self
