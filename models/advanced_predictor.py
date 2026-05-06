import pandas as pd
import numpy as np
import logging
from typing import Tuple, Dict, List
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings

warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class AdvancedPredictor:
    """Multiple advanced ML models for stock price prediction"""
    
    def __init__(self):
        """Initialize with multiple models"""
        self.models = {
            'random_forest': RandomForestRegressor(
                n_estimators=150, 
                max_depth=25, 
                random_state=42, 
                n_jobs=-1,
                min_samples_split=5,
                min_samples_leaf=2
            ),
            'gradient_boosting': GradientBoostingRegressor(
                n_estimators=150, 
                learning_rate=0.08, 
                max_depth=6, 
                subsample=0.8,
                random_state=42
            ),
            'adaboost': AdaBoostRegressor(
                n_estimators=100,
                learning_rate=0.08,
                random_state=42
            ),
            'ridge_regression': Ridge(alpha=1.0),
            'mlp': MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),
                max_iter=1000,
                learning_rate_init=0.001,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1
            ),
            'svr': SVR(kernel='rbf', C=100, gamma='scale', epsilon=0.1)
        }
        
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model_performances = {}
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
    
    def predict(self, historical_data: pd.DataFrame, periods: int = 30, 
                model_type: str = 'ensemble') -> Dict:
        """
        Predict stock prices using specified model
        
        Args:
            historical_data: Processed historical data with all indicators
            periods: Number of days to predict
            model_type: Type of model to use ('ensemble', 'random_forest', etc.)
        
        Returns:
            Dictionary with predictions and metadata
        """
        try:
            logger.info(f"Generating {periods}-period predictions using {model_type}")
            
            # Prepare features
            X, y, feature_names = self._prepare_features(historical_data)
            
            if len(X) < 50:
                logger.warning(f"Insufficient data: {len(X)} records. Using trend-based prediction.")
                return self._trend_based_forecast(historical_data, periods)
            
            # Train and predict
            if model_type == 'ensemble':
                predictions = self._ensemble_predict(X, y, historical_data, periods, feature_names)
            else:
                predictions = self._single_model_predict(X, y, historical_data, periods, feature_names, model_type)
            
            logger.info(f"Generated {len(predictions['predictions'])} predictions")
            return predictions
        
        except Exception as e:
            logger.error(f"Error generating predictions: {str(e)}")
            return self._trend_based_forecast(historical_data, periods)
    
    def _prepare_features(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Prepare comprehensive feature matrix"""
        
        # All available features in priority order
        feature_cols = [
            'Close', 'Volume', 'MA_5', 'MA_10', 'MA_20', 'MA_50', 'MA_200',
            'EMA_12', 'EMA_26', 'RSI', 'MACD', 'MACD_Histogram', 'Signal_Line',
            'ATR', 'Volatility', 'Stochastic_K', 'Stochastic_D', 'CCI',
            'Momentum_10', 'Momentum_20', 'ROC_12', 'Volume_Ratio',
            'High_Low_Range', 'Close_Open_Range', 'BB_Upper', 'BB_Lower'
        ]
        
        # Filter available features
        available_features = [col for col in feature_cols if col in data.columns]
        logger.info(f"Using {len(available_features)} features for prediction")
        
        # Create feature matrix
        feature_data = data[available_features].copy()
        
        # Handle NaN values
        feature_data = feature_data.fillna(method='bfill').fillna(method='ffill')
        
        # Normalize features
        feature_data_scaled = self.feature_scaler.fit_transform(feature_data)
        
        # Create lagged features
        X, y = self._create_lagged_features(feature_data_scaled, data['Close'].values, lookback=20)
        
        return X, y, available_features
    
    def _create_lagged_features(self, features: np.ndarray, prices: np.ndarray, 
                               lookback: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        """Create lagged features for time-series"""
        X, y = [], []
        
        for i in range(lookback, len(features)):
            X.append(features[i - lookback:i].flatten())
            y.append(prices[i])
        
        return np.array(X), np.array(y)
    
    def _ensemble_predict(self, X: np.ndarray, y: np.ndarray, 
                         historical_data: pd.DataFrame, periods: int,
                         feature_names: list) -> Dict:
        """Ensemble prediction using all models"""
        from datetime import timedelta
        
        # Split data
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        # Train all models and evaluate
        model_weights = {}
        trained_models = {}
        predictions_dict = {}
        
        for model_name, model in self.models.items():
            try:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                # Calculate metrics
                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                # Weight based on R² score
                weight = max(r2, 0.1)
                model_weights[model_name] = weight
                trained_models[model_name] = model
                
                logger.info(f"{model_name}: R²={r2:.4f}, MAE={mae:.2f}, MSE={mse:.2f}")
                
                self.model_performances[model_name] = {
                    'r2_score': float(r2),
                    'mae': float(mae),
                    'mse': float(mse)
                }
            
            except Exception as e:
                logger.error(f"Error training {model_name}: {str(e)}")
                model_weights[model_name] = 0.1
        
        # Normalize weights
        total_weight = sum(model_weights.values())
        model_weights = {k: v / total_weight for k, v in model_weights.items()}
        logger.info(f"Model weights: {model_weights}")
        
        # Generate future predictions
        future_predictions = []
        last_date = historical_data.index[-1]
        last_price = historical_data['Close'].iloc[-1]
        current_features = X[-1:].copy()
        
        # Volatility for uncertainty
        returns = historical_data['Daily_Change_Percent'].tail(30).values
        volatility = np.std(returns) if len(returns) > 0 else 2.0
        trend = np.mean(returns) if len(returns) > 0 else 0.0
        
        for i in range(periods):
            # Get predictions from all models
            model_preds = {}
            for model_name, model in trained_models.items():
                try:
                    pred = model.predict(current_features)[0]
                    model_preds[model_name] = pred
                except:
                    model_preds[model_name] = future_predictions[-1] if future_predictions else last_price
            
            # Weighted ensemble prediction
            ensemble_pred = sum(model_preds[name] * model_weights[name] 
                              for name in trained_models.keys())
            
            # Apply trend damping
            trend_adjustment = trend * (1 - i / (periods * 2))
            ensemble_pred += trend_adjustment
            
            future_predictions.append(ensemble_pred)
            
            # Update features for next iteration (simplified)
            current_features[0, 0] = ensemble_pred / np.max(historical_data['Close'].values)
        
        # Create prediction dataframe
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=periods,
            freq='D'
        )
        
        # Convert to numpy for processing
        future_predictions = np.array(future_predictions)
        
        # Calculate confidence intervals with volatility and forecast horizon
        upper_bound = future_predictions * (1 + (volatility / 100) * (1 + 0.01 * np.arange(periods)))
        lower_bound = future_predictions * (1 - (volatility / 100) * (1 + 0.01 * np.arange(periods)))
        
        pred_df = pd.DataFrame({
            'Date': future_dates,
            'Predicted_Price': future_predictions,
            'Upper_Bound': upper_bound,
            'Lower_Bound': lower_bound,
            'Change': np.diff(future_predictions, prepend=last_price),
            'Change_Percent': (np.diff(future_predictions, prepend=last_price) / last_price) * 100
        })
        
        return {
            'predictions': pred_df,
            'model_info': {
                'models_used': list(trained_models.keys()),
                'weights': model_weights,
                'performances': self.model_performances,
                'confidence': 'High' if len(X) > 200 else 'Medium' if len(X) > 100 else 'Low'
            }
        }
    
    def _single_model_predict(self, X: np.ndarray, y: np.ndarray,
                             historical_data: pd.DataFrame, periods: int,
                             feature_names: list, model_type: str) -> Dict:
        """Single model prediction"""
        from datetime import timedelta
        
        if model_type not in self.models:
            logger.warning(f"Model {model_type} not found. Using ensemble instead.")
            return self._ensemble_predict(X, y, historical_data, periods, feature_names)
        
        # Split data
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        # Train model
        model = self.models[model_type]
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        logger.info(f"{model_type}: R²={r2:.4f}, MAE={mae:.2f}")
        
        # Generate predictions
        future_predictions = []
        last_date = historical_data.index[-1]
        last_price = historical_data['Close'].iloc[-1]
        current_features = X[-1:].copy()
        
        volatility = np.std(historical_data['Daily_Change_Percent'].tail(30))
        
        for _ in range(periods):
            pred = model.predict(current_features)[0]
            future_predictions.append(pred)
            current_features[0, 0] = pred / np.max(historical_data['Close'].values)
        
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=periods,
            freq='D'
        )
        
        future_predictions = np.array(future_predictions)
        upper_bound = future_predictions * (1 + (volatility / 100) * 1.5)
        lower_bound = future_predictions * (1 - (volatility / 100) * 1.5)
        
        pred_df = pd.DataFrame({
            'Date': future_dates,
            'Predicted_Price': future_predictions,
            'Upper_Bound': upper_bound,
            'Lower_Bound': lower_bound,
            'Change': np.diff(future_predictions, prepend=last_price),
            'Change_Percent': (np.diff(future_predictions, prepend=last_price) / last_price) * 100
        })
        
        return {
            'predictions': pred_df,
            'model_info': {
                'model_used': model_type,
                'r2_score': float(r2),
                'mae': float(mae),
                'confidence': 'High' if r2 > 0.7 else 'Medium' if r2 > 0.5 else 'Low'
            }
        }
    
    def _trend_based_forecast(self, data: pd.DataFrame, periods: int) -> Dict:
        """Fallback trend-based forecast"""
        from datetime import timedelta
        
        logger.warning("Using trend-based forecast as fallback")
        
        last_price = data['Close'].iloc[-1]
        last_date = data.index[-1]
        
        recent_prices = data['Close'].tail(30).values
        trend = (recent_prices[-1] - recent_prices[0]) / len(recent_prices)
        
        returns = data['Daily_Change_Percent'].tail(30).values
        volatility = np.std(returns) if len(returns) > 0 else 2.0
        
        predictions = []
        current_price = last_price
        
        for i in range(periods):
            trend_factor = trend * (1 - i / (periods * 3))
            random_walk = np.random.normal(0, volatility / 100 * current_price)
            next_price = current_price + trend_factor + random_walk
            predictions.append(next_price)
            current_price = next_price
        
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=periods,
            freq='D'
        )
        
        upper_bound = np.array(predictions) * (1 + (volatility / 100) * 1.5)
        lower_bound = np.array(predictions) * (1 - (volatility / 100) * 1.5)
        
        pred_df = pd.DataFrame({
            'Date': future_dates,
            'Predicted_Price': predictions,
            'Upper_Bound': upper_bound,
            'Lower_Bound': lower_bound,
            'Change': np.diff(predictions, prepend=last_price),
            'Change_Percent': (np.diff(predictions, prepend=last_price) / last_price) * 100
        })
        
        return {
            'predictions': pred_df,
            'model_info': {
                'model_used': 'Trend-Based',
                'confidence': 'Low'
            }
        }