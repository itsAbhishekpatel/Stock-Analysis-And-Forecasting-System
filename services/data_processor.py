import pandas as pd
import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class DataProcessor:
    """Processes stock data for analysis and prediction"""
    
    @staticmethod
    def process_data(df: pd.DataFrame) -> pd.DataFrame:
        """
        Process raw stock data with comprehensive technical indicators
        
        Args:
            df: Raw DataFrame with OHLCV data
        
        Returns:
            Processed DataFrame with additional indicators
        """
        try:
            # Make a copy to avoid modifying original
            data = df.copy()
            
            # Basic calculations
            data['Daily_Change'] = data['Close'].diff()
            data['Daily_Change_Percent'] = data['Close'].pct_change() * 100
            
            # Moving Averages
            data['MA_5'] = data['Close'].rolling(window=5).mean()
            data['MA_10'] = data['Close'].rolling(window=10).mean()
            data['MA_20'] = data['Close'].rolling(window=20).mean()
            data['MA_50'] = data['Close'].rolling(window=50).mean()
            data['MA_200'] = data['Close'].rolling(window=200).mean()
            
            # Exponential Moving Averages
            data['EMA_12'] = data['Close'].ewm(span=12, adjust=False).mean()
            data['EMA_26'] = data['Close'].ewm(span=26, adjust=False).mean()
            
            # RSI (Relative Strength Index)
            data['RSI'] = DataProcessor._calculate_rsi(data['Close'], period=14)
            
            # MACD (Moving Average Convergence Divergence)
            data['MACD'], data['Signal_Line'], data['MACD_Histogram'] = DataProcessor._calculate_macd(data['Close'])
            
            # Bollinger Bands
            data['BB_Upper'], data['BB_Middle'], data['BB_Lower'] = DataProcessor._calculate_bollinger_bands(data['Close'])
            
            # ATR (Average True Range) - Volatility
            data['ATR'] = DataProcessor._calculate_atr(data)
            
            # Volatility
            data['Volatility'] = data['Daily_Change_Percent'].rolling(window=20).std()
            
            # Average Volume
            data['Avg_Volume_20'] = data['Volume'].rolling(window=20).mean()
            data['Volume_Ratio'] = data['Volume'] / data['Avg_Volume_20']
            
            # Momentum
            data['Momentum_10'] = data['Close'].diff(10)
            data['Momentum_20'] = data['Close'].diff(20)
            
            # Rate of Change (ROC)
            data['ROC_12'] = ((data['Close'] - data['Close'].shift(12)) / data['Close'].shift(12)) * 100
            
            # Stochastic Oscillator
            data['Stochastic_K'], data['Stochastic_D'] = DataProcessor._calculate_stochastic(data['Close'])
            
            # CCI (Commodity Channel Index)
            data['CCI'] = DataProcessor._calculate_cci(data)
            
            # Price Range
            data['High_Low_Range'] = data['High'] - data['Low']
            data['Close_Open_Range'] = data['Close'] - data['Open']
            
            # Drop NaN values from calculations
            data = data.dropna()
            
            logger.info(f"Processed data with {len(data)} records and {len(data.columns)} features")
            return data
        
        except Exception as e:
            logger.error(f"Error processing data: {str(e)}")
            raise
    
    @staticmethod
    def _calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index (RSI)"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    @staticmethod
    def _calculate_macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple:
        """Calculate MACD"""
        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()
        
        macd = ema_fast - ema_slow
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        macd_histogram = macd - signal_line
        
        return macd, signal_line, macd_histogram
    
    @staticmethod
    def _calculate_bollinger_bands(prices: pd.Series, period: int = 20, num_std: float = 2) -> tuple:
        """Calculate Bollinger Bands"""
        sma = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        
        upper_band = sma + (std * num_std)
        lower_band = sma - (std * num_std)
        
        return upper_band, sma, lower_band
    
    @staticmethod
    def _calculate_atr(data: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range"""
        high_low = data['High'] - data['Low']
        high_close = abs(data['High'] - data['Close'].shift())
        low_close = abs(data['Low'] - data['Close'].shift())
        
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(window=period).mean()
        
        return atr
    
    @staticmethod
    def _calculate_stochastic(prices: pd.Series, period: int = 14, smooth_k: int = 3, smooth_d: int = 3) -> tuple:
        """Calculate Stochastic Oscillator"""
        lowest_low = prices.rolling(window=period).min()
        highest_high = prices.rolling(window=period).max()
        
        k_percent = 100 * ((prices - lowest_low) / (highest_high - lowest_low))
        k_percent_smooth = k_percent.rolling(window=smooth_k).mean()
        d_percent = k_percent_smooth.rolling(window=smooth_d).mean()
        
        return k_percent_smooth, d_percent
    
    @staticmethod
    def _calculate_cci(data: pd.DataFrame, period: int = 20) -> pd.Series:
        """Calculate Commodity Channel Index"""
        typical_price = (data['High'] + data['Low'] + data['Close']) / 3
        sma = typical_price.rolling(window=period).mean()
        mad = typical_price.rolling(window=period).apply(lambda x: np.abs(x - x.mean()).mean())
        
        cci = (typical_price - sma) / (0.015 * mad)
        
        return cci
    
    @staticmethod
    def normalize_data(df: pd.DataFrame, columns: list) -> pd.DataFrame:
        """Normalize specific columns"""
        from sklearn.preprocessing import MinMaxScaler
        
        data = df.copy()
        scaler = MinMaxScaler(feature_range=(0, 1))
        
        for col in columns:
            if col in data.columns:
                data[f'{col}_normalized'] = scaler.fit_transform(data[[col]])
        
        return data
    
    @staticmethod
    def prepare_sequences(data: np.ndarray, seq_length: int) -> tuple:
        """Prepare sequences for LSTM model"""
        X, y = [], []
        
        for i in range(len(data) - seq_length):
            X.append(data[i:i + seq_length])
            y.append(data[i + seq_length])
        
        return np.array(X), np.array(y)