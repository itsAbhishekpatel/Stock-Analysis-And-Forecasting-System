import yfinance as yf
import pandas as pd
import logging
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)


class StockDataFetcher:
    """Fetches stock data from Yahoo Finance API"""
    
    def __init__(self):
        """Initialize the data fetcher"""
        self.cache = {}
        self.nse_stocks = self._load_nse_stocks()
    
    def _load_nse_stocks(self) -> list:
        """
        Load list of NSE (National Stock Exchange) stocks
        This can be expanded with a CSV file or database
        """
        # Sample NSE stocks - can be extended
        nse_stocks = [
            'RELIANCE.NS',
            'TCS.NS',
            'INFY.NS',
            'WIPRO.NS',
            'HDFC.NS',
            'ICICIBANK.NS',
            'AXISX.NS',
            'MARUTI.NS',
            'SUNPHARMA.NS',
            'BAJAJFINSV.NS',
            'HDFCBANK.NS',
            'KOTAKBANK.NS',
            'ASIANPAINT.NS',
            'LT.NS',
            'NESTLEIND.NS'
        ]
        return nse_stocks
    
    def get_available_stocks(self) -> list:
        """Get list of available stocks"""
        # Return stock symbols without .NS suffix for display
        return [stock.replace('.NS', '') for stock in self.nse_stocks]
    
    def fetch_historical_data(self, symbol: str, period: str = '1y') -> Optional[pd.DataFrame]:
        """
        Fetch historical stock data
        
        Args:
            symbol: Stock symbol (e.g., 'RELIANCE', 'TCS')
            period: Time period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y')
        
        Returns:
            DataFrame with historical data or None if error
        """
        try:
            # Add .NS suffix for NSE stocks
            nse_symbol = f"{symbol}.NS"
            
            logger.info(f"Fetching data for {nse_symbol}")
            
            # Check cache
            cache_key = f"{nse_symbol}_{period}"
            if cache_key in self.cache:
                logger.info(f"Using cached data for {nse_symbol}")
                return self.cache[cache_key]
            
            # Fetch from Yahoo Finance
            ticker = yf.Ticker(nse_symbol)
            df = ticker.history(period=period)
            
            if df.empty:
                logger.warning(f"No data found for {nse_symbol}")
                return None
            
            # Cache the data
            self.cache[cache_key] = df
            
            logger.info(f"Successfully fetched {len(df)} records for {nse_symbol}")
            return df
        
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {str(e)}")
            return None
    
    def fetch_intraday_data(self, symbol: str, interval: str = '1h') -> Optional[pd.DataFrame]:
        """
        Fetch intraday stock data
        
        Args:
            symbol: Stock symbol
            interval: Time interval ('1m', '5m', '15m', '30m', '1h', '1d')
        
        Returns:
            DataFrame with intraday data or None if error
        """
        try:
            nse_symbol = f"{symbol}.NS"
            logger.info(f"Fetching intraday data for {nse_symbol} with interval {interval}")
            
            ticker = yf.Ticker(nse_symbol)
            df = ticker.history(period='7d', interval=interval)
            
            if df.empty:
                logger.warning(f"No intraday data found for {nse_symbol}")
                return None
            
            return df
        
        except Exception as e:
            logger.error(f"Error fetching intraday data for {symbol}: {str(e)}")
            return None
    
    def fetch_multiple_stocks(self, symbols: list, period: str = '1y') -> dict:
        """
        Fetch data for multiple stocks
        
        Args:
            symbols: List of stock symbols
            period: Time period
        
        Returns:
            Dictionary with symbol as key and DataFrame as value
        """
        results = {}
        for symbol in symbols:
            data = self.fetch_historical_data(symbol, period)
            if data is not None:
                results[symbol] = data
        
        return results
    
    def clear_cache(self):
        """Clear the cache"""
        self.cache.clear()
        logger.info("Cache cleared")