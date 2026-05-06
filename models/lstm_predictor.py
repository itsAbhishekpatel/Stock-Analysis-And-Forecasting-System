import numpy as np
import pandas as pd
import logging
from typing import Tuple
import warnings

warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

try:
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from sklearn.preprocessing import MinMaxScaler
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    logger.warning("TensorFlow not available. LSTM model will not be used.")


class LSTMPredictor:
    """LSTM-based stock price prediction"""
    
    def __init__(self, lookback: int = 60):
        """
        Initialize LSTM predictor
        
        Args:
            lookback: Number of days to look back
        """
        self.lookback = lookback
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        self.tensorflow_available = TENSORFLOW_AVAILABLE
    
    def build_model(self, input_shape: Tuple[int, int]) -> Sequential:
        """
        Build LSTM neural network
        
        Args:
            input_shape: Shape of input data (lookback, num_features)
        
        Returns:
            Compiled Keras model
        """
        if not self.tensorflow_available:
            logger.error("TensorFlow not available")
            return None
        
        model = Sequential([
            LSTM(units=50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(units=50, return_sequences=True),
            Dropout(0.2),
            LSTM(units=50),
            Dropout(0.2),
            Dense(units=25),
            Dense(units=1)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        
        return model
    
    def prepare_data(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for LSTM
        
        Args:
            data: Input data
        
        Returns:
            Tuple of (X, y)
        """
        X, y = [], []
        
        for i in range(len(data) - self.lookback):
            X.append(data[i:i + self.lookback])
            y.append(data[i + self.lookback])
        
        return np.array(X), np.array(y)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              epochs: int = 50, batch_size: int = 32) -> dict:
        """
        Train the LSTM model
        
        Args:
            X_train: Training features
            y_train: Training targets
            epochs: Number of training epochs
            batch_size: Batch size
        
        Returns:
            Training history
        """
        if not self.tensorflow_available:
            logger.error("TensorFlow not available for training")
            return {}
        
        self.model = self.build_model((X_train.shape[1], X_train.shape[2]))
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=0
        )
        
        logger.info("LSTM model training completed")
        return history.history
    
    def predict(self, X: np.ndarray, periods: int = 30) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Input features
            periods: Number of periods to predict
        
        Returns:
            Predictions array
        """
        if not self.tensorflow_available or self.model is None:
            logger.error("Model not available for prediction")
            return np.array([])
        
        predictions = []
        current_seq = X[-1:].copy()
        
        for _ in range(periods):
            next_pred = self.model.predict(current_seq, verbose=0)[0, 0]
            predictions.append(next_pred)
            
            # Update sequence
            current_seq = np.append(current_seq[:, 1:, :], 
                                   [[[next_pred]]], axis=1)
        
        return np.array(predictions)