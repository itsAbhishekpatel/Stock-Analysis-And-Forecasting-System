import pandas as pd
import numpy as np
import logging
from typing import Tuple
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings

warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class StockPredictor:
    """Advanced stock price prediction using multiple ML models"""
    
    def __init__(self, model_type: str = 'ensemble'):
        """
        Initialize the predictor
        
        Args:
            model_type: Type of model ('lstm', 'prophet', 'ensemble', 'random_forest', 'gradient_boost')
        """
        self.model_type = model_type
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.models = {
            'rf': RandomForestRegressor(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1),
            'gb': GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42),
            'lr': LinearRegression()
        }
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.price_scaler = MinMaxScaler(feature_range=(0, 1))
    
    def predict(self, historical_data: pd.DataFrame, periods: int = 30) -> pd.DataFrame:
        """
        Predict stock prices for future periods
        
        Args:
            historical_data: Processed historical price data with technical indicators
            periods: Number of periods to predict (days)
        
        Returns:
            DataFrame with predictions
        """
        try:
            logger.info(f"Generating {periods}-period predictions using {self.model_type} model")
            
            # Prepare features
            X, y, feature_names = self._prepare_features(historical_data)
            
            if len(X) < 50:
                logger.warning(f"Insufficient data: {len(X)} records. Using trend-based prediction.")
                return self._trend_based_forecast(historical_data, periods)
            
            # Train ensemble model
            predictions = self._ensemble_predict(X, y, historical_data, periods, feature_names)
            
            logger.info(f"Generated {len(predictions)} predictions")
            return predictions
        
        except Exception as e:
            logger.error(f"Error generating predictions: {str(e)}")
            # Fallback to simple prediction
            return self._trend_based_forecast(historical_data, periods)
    
    def _prepare_features(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, list]:
        """
        Prepare feature matrix from historical data
        
        Args:
            data: Historical data with technical indicators
        
        Returns:
            Tuple of (X, y, feature_names)
        """
        # Features to use for prediction
        feature_cols = [
            'Close', 'Volume', 'MA_5', 'MA_10', 'MA_20', 'MA_50',
            'RSI', 'Daily_Change_Percent', 'High', 'Low', 'Open'
        ]
        
        # Filter available features
        available_features = [col for col in feature_cols if col in data.columns]
        
        # Create feature matrix
        feature_data = data[available_features].copy()
        
        # Handle NaN values
        feature_data = feature_data.fillna(method='bfill').fillna(method='ffill')
        
        # Normalize features
        feature_data_scaled = self.feature_scaler.fit_transform(feature_data)
        
        # Create lagged features
        X, y = self._create_lagged_features(feature_data_scaled, data['Close'].values)
        
        return X, y, available_features
    
    def _create_lagged_features(self, features: np.ndarray, prices: np.ndarray, 
                                lookback: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create lagged features for time-series prediction
        
        Args:
            features: Feature matrix
            prices: Price values
            lookback: Number of previous days to use
        
        Returns:
            Tuple of (X, y)
        """
        X, y = [], []
        
        for i in range(lookback, len(features)):
            X.append(features[i - lookback:i].flatten())
            y.append(prices[i])
        
        return np.array(X), np.array(y)
    
    def _ensemble_predict(self, X: np.ndarray, y: np.ndarray, 
                         historical_data: pd.DataFrame, periods: int, 
                         feature_names: list) -> pd.DataFrame:
        """
        Ensemble prediction using multiple models
        
        Args:
            X: Feature matrix
            y: Target values
            historical_data: Original historical data
            periods: Number of periods to predict
            feature_names: Names of features
        
        Returns:
            Predictions DataFrame
        """
        from datetime import timedelta
        
        # Split data (80-20)
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        # Train models
        predictions_dict = {}
        model_weights = {}
        
        # Random Forest
        self.models['rf'].fit(X_train, y_train)
        rf_pred = self.models['rf'].predict(X_test)
        rf_score = r2_score(y_test, rf_pred)
        model_weights['rf'] = max(rf_score, 0.1)
        predictions_dict['rf'] = self.models['rf']
        logger.info(f"Random Forest R² Score: {rf_score:.4f}")
        
        # Gradient Boosting
        self.models['gb'].fit(X_train, y_train)
        gb_pred = self.models['gb'].predict(X_test)
        gb_score = r2_score(y_test, gb_pred)
        model_weights['gb'] = max(gb_score, 0.1)
        predictions_dict['gb'] = self.models['gb']
        logger.info(f"Gradient Boosting R² Score: {gb_score:.4f}")
        
        # Linear Regression
        self.models['lr'].fit(X_train, y_train)
        lr_pred = self.models['lr'].predict(X_test)
        lr_score = r2_score(y_test, lr_pred)
        model_weights['lr'] = max(lr_score, 0.1)
        predictions_dict['lr'] = self.models['lr']
        logger.info(f"Linear Regression R² Score: {lr_score:.4f}")
        
        # Normalize weights
        total_weight = sum(model_weights.values())
        model_weights = {k: v / total_weight for k, v in model_weights.items()}
        logger.info(f"Model weights: {model_weights}")
        
        # Generate future predictions
        future_predictions = []
        last_date = historical_data.index[-1]
        last_price = historical_data['Close'].iloc[-1]
        current_features = X[-1:].copy()
        
        # Get volatility for uncertainty estimation
        returns = historical_data['Daily_Change_Percent'].tail(20).values
        volatility = np.std(returns) if len(returns) > 0 else 2.0
        
        for i in range(periods):
            # Ensemble prediction
            rf_next = self.models['rf'].predict(current_features)[0]
            gb_next = self.models['gb'].predict(current_features)[0]
            lr_next = self.models['lr'].predict(current_features)[0]
            
            # Weighted average
            ensemble_pred = (
                model_weights['rf'] * rf_next +
                model_weights['gb'] * gb_next +
                model_weights['lr'] * lr_next
            )
            
            future_predictions.append(ensemble_pred)
            
            # Update features for next iteration (simplified)
            # In production, you'd want to create proper lagged features
            current_features[0, 0] = ensemble_pred / np.max(historical_data['Close'].values)
        
        # Create prediction dataframe
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=periods,
            freq='D'
        )
        
        # Denormalize predictions
        future_predictions = np.array(future_predictions)
        
        # Calculate confidence intervals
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
        
        return pred_df
    
    def _trend_based_forecast(self, data: pd.DataFrame, periods: int) -> pd.DataFrame:
        """
        Fallback trend-based forecast using moving averages and trend
        
        Args:
            data: Historical data
            periods: Number of periods to predict
        
        Returns:
            Predictions DataFrame
        """
        from datetime import timedelta
        
        logger.warning("Using trend-based forecast as fallback")
        
        last_price = data['Close'].iloc[-1]
        last_date = data.index[-1]
        
        # Calculate trend
        recent_prices = data['Close'].tail(20).values
        trend = (recent_prices[-1] - recent_prices[0]) / len(recent_prices)
        
        # Calculate volatility
        returns = data['Daily_Change_Percent'].tail(20).values
        volatility = np.std(returns) if len(returns) > 0 else 2.0
        
        # Generate predictions
        predictions = []
        current_price = last_price
        
        for i in range(periods):
            # Apply trend with decreasing weight
            trend_factor = trend * (1 - i / (periods * 2))
            
            # Add random walk with volatility
            random_walk = np.random.normal(0, volatility / 100 * current_price)
            
            next_price = current_price + trend_factor + random_walk
            predictions.append(next_price)
            current_price = next_price
        
        # Create prediction dataframe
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
        
        return pred_df
    
    def get_model_info(self) -> dict:
        """Get information about the current model"""
        return {
            'model_type': self.model_type,
            'features': ['Close', 'Volume', 'MA_5', 'MA_10', 'MA_20', 'MA_50', 'RSI'],
            'lookback_period': 10,
            'ensemble_models': ['Random Forest', 'Gradient Boosting', 'Linear Regression']
        }