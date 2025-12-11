import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import accuracy_score, f1_score
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn

class XGBoostTasteClassifier:
    def __init__(self, n_estimators=1000, max_depth=8, learning_rate=0.05):
        self.params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'n_jobs': -1
        }
        self.models = {}
        self.taste_labels = ['sweet', 'salty', 'sour', 'bitter', 'umami', 'astringent', 'bland', 'mixed']
        
    def fit(self, X, y):
        """Train separate XGBoost for each taste"""
        for i, taste in enumerate(self.taste_labels):
            self.models[taste] = xgb.XGBClassifier(**self.params)
            self.models[taste].fit(X, y[:, i])
        return self
    
    def predict_proba(self, X):
        """Predict probabilities for all tastes"""
        probs = np.zeros((X.shape[0], len(self.taste_labels)))
        for i, taste in enumerate(self.taste_labels):
            probs[:, i] = self.models[taste].predict_proba(X)[:, 1]
        return probs
    
    def predict(self, X, threshold=0.5):
        """Binary predictions with threshold"""
        probs = self.predict_proba(X)
        return (probs > threshold).astype(int)

class PLSDAClassifier:
    def __init__(self, n_components=15):
        self.n_components = n_components
        self.models = {}
        self.taste_labels = ['sweet', 'salty', 'sour', 'bitter', 'umami', 'astringent', 'bland', 'mixed']
        
    def fit(self, X, y):
        """Train PLS-DA for each taste"""
        for i, taste in enumerate(self.taste_labels):
            self.models[taste] = PLSRegression(n_components=self.n_components)
            self.models[taste].fit(X, y[:, i])
        return self
    
    def predict_proba(self, X):
        """Predict probabilities using PLS scores"""
        probs = np.zeros((X.shape[0], len(self.taste_labels)))
        for i, taste in enumerate(self.taste_labels):
            scores = self.models[taste].predict(X).flatten()
            # Convert PLS scores to probabilities using sigmoid
            probs[:, i] = 1 / (1 + np.exp(-scores))
        return probs
    
    def predict(self, X, threshold=0.5):
        """Binary predictions with threshold"""
        probs = self.predict_proba(X)
        return (probs > threshold).astype(int)

class ChemicalMapper:
    def __init__(self):
        self.chemical_model = None
        self.taste_rules = {
            'sweet': lambda x: self._sigmoid(x['sugar'] - 2.0),
            'sour': lambda x: self._sigmoid(x['acid'] - 0.5),
            'salty': lambda x: self._sigmoid(x['salt'] - 1.0),
            'bitter': lambda x: self._sigmoid(x['alkaloid'] - 50.0),
            'umami': lambda x: self._sigmoid(x['glutamate'] - 10.0),
            'astringent': lambda x: self._sigmoid(x['tannin'] - 5.0),
            'bland': lambda x: 1.0 - max(x['sugar'], x['acid'], x['salt']) / 10.0,
            'mixed': lambda x: min(1.0, sum([x['sugar'], x['acid'], x['salt']]) / 15.0)
        }
    
    @staticmethod
    def _sigmoid(x):
        return 1 / (1 + np.exp(-x))
    
    def fit_chemical_predictor(self, X, chemical_targets):
        """Train model to predict chemical composition from spectra"""
        self.chemical_model = MultiOutputClassifier(
            RandomForestClassifier(n_estimators=500, random_state=42)
        )
        self.chemical_model.fit(X, chemical_targets)
        return self
    
    def predict_chemicals(self, X):
        """Predict chemical composition"""
        if self.chemical_model is None:
            raise ValueError("Chemical predictor not fitted")
        return self.chemical_model.predict(X)
    
    def chemicals_to_taste(self, chemicals):
        """Map chemical composition to taste probabilities"""
        taste_probs = np.zeros((chemicals.shape[0], 8))
        
        for i, sample in enumerate(chemicals):
            chem_dict = {
                'sugar': sample[0], 'acid': sample[1], 'salt': sample[2],
                'alkaloid': sample[3], 'glutamate': sample[4], 'tannin': sample[5]
            }
            
            for j, (taste, rule) in enumerate(self.taste_rules.items()):
                taste_probs[i, j] = rule(chem_dict)
        
        return taste_probs

class HybridEnsemble:
    def __init__(self, cnn_model, xgb_weight=0.3, pls_weight=0.2, 
                 cnn_weight=0.4, chemical_weight=0.1):
        self.cnn_model = cnn_model
        self.xgb_model = XGBoostTasteClassifier()
        self.pls_model = PLSDAClassifier()
        self.chemical_mapper = ChemicalMapper()
        
        # Ensemble weights
        self.weights = {
            'xgb': xgb_weight,
            'pls': pls_weight,
            'cnn': cnn_weight,
            'chemical': chemical_weight
        }
        
        # Normalize weights
        total_weight = sum(self.weights.values())
        self.weights = {k: v/total_weight for k, v in self.weights.items()}
    
    def fit(self, X_processed, X_raw, y, chemical_targets=None):
        """Train all ensemble components"""
        # Train traditional ML models on processed features
        self.xgb_model.fit(X_processed, y)
        self.pls_model.fit(X_processed, y)
        
        # Train chemical mapper if targets provided
        if chemical_targets is not None:
            self.chemical_mapper.fit_chemical_predictor(X_processed, chemical_targets)
        
        return self
    
    def predict_proba(self, X_processed, X_raw=None):
        """Ensemble prediction combining all models"""
        # Get predictions from each model
        xgb_probs = self.xgb_model.predict_proba(X_processed)
        pls_probs = self.pls_model.predict_proba(X_processed)
        
        # CNN prediction (assuming X_raw is spectral data)
        if X_raw is not None:
            self.cnn_model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_raw).unsqueeze(1)
                cnn_logits = self.cnn_model(X_tensor)
                cnn_probs = torch.sigmoid(cnn_logits).numpy()
        else:
            cnn_probs = np.zeros_like(xgb_probs)
        
        # Chemical mapping prediction
        try:
            chemicals = self.chemical_mapper.predict_chemicals(X_processed)
            chemical_probs = self.chemical_mapper.chemicals_to_taste(chemicals)
        except:
            chemical_probs = np.zeros_like(xgb_probs)
        
        # Weighted ensemble
        ensemble_probs = (
            self.weights['xgb'] * xgb_probs +
            self.weights['pls'] * pls_probs +
            self.weights['cnn'] * cnn_probs +
            self.weights['chemical'] * chemical_probs
        )
        
        return ensemble_probs
    
    def predict(self, X_processed, X_raw=None, threshold=0.5):
        """Binary predictions with threshold"""
        probs = self.predict_proba(X_processed, X_raw)
        return (probs > threshold).astype(int)
    
    def get_feature_importance(self):
        """Get feature importance from XGBoost models"""
        importance_dict = {}
        for taste, model in self.xgb_model.models.items():
            importance_dict[taste] = model.feature_importances_
        return importance_dict

def optimize_ensemble_weights(models, X_val, y_val, metric='f1_macro'):
    """Optimize ensemble weights using validation data"""
    from scipy.optimize import minimize
    
    def objective(weights):
        weights = weights / np.sum(weights)  # Normalize
        
        # Get predictions from each model
        preds = []
        for model in models:
            if hasattr(model, 'predict_proba'):
                pred = model.predict_proba(X_val)
            else:
                pred = model.predict(X_val)
            preds.append(pred)
        
        # Weighted ensemble
        ensemble_pred = sum(w * p for w, p in zip(weights, preds))
        ensemble_binary = (ensemble_pred > 0.5).astype(int)
        
        # Calculate metric
        if metric == 'f1_macro':
            score = f1_score(y_val, ensemble_binary, average='macro')
        else:
            score = accuracy_score(y_val, ensemble_binary)
        
        return -score  # Minimize negative score
    
    # Initial weights
    n_models = len(models)
    initial_weights = np.ones(n_models) / n_models
    
    # Constraints: weights sum to 1, all positive
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    bounds = [(0, 1) for _ in range(n_models)]
    
    result = minimize(objective, initial_weights, method='SLSQP',
                     bounds=bounds, constraints=constraints)
    
    return result.x