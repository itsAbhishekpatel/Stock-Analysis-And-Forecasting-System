import pandas as pd
import numpy as np
import logging
from typing import Dict
import requests
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class MarketDataFetcher:
    """Fetch market-wide data for sentiment analysis"""
    
    def __init__(self):
        """Initialize market data fetcher"""
        self.cache = {}
        self.cache_timeout = 3600  # 1 hour
    
    def get_market_indices(self) -> Dict:
        """
        Get major Indian market indices
        Includes: Sensex, Nifty 50, Nifty Bank, etc.
        """
        try:
            indices_data = {
                'sensex': self._get_sensex(),
                'nifty50': self._get_nifty50(),
                'nifty_bank': self._get_nifty_bank(),
                'market_breadth': self._get_market_breadth()
            }
            
            logger.info("Market indices fetched successfully")
            return indices_data
        
        except Exception as e:
            logger.error(f"Error fetching market indices: {str(e)}")
            return self._neutral_indices()
    
    def _get_sensex(self) -> Dict:
        """Get Sensex data"""
        try:
            # Using yfinance for BSE Sensex
            import yfinance as yf
            sensex = yf.Ticker("^BSESN")
            hist = sensex.history(period='1d')
            
            if not hist.empty:
                change = hist['Close'].iloc[-1] - hist['Open'].iloc[0]
                change_percent = (change / hist['Open'].iloc[0]) * 100
                
                return {
                    'index': 'Sensex (BSE)',
                    'value': float(hist['Close'].iloc[-1]),
                    'change': float(change),
                    'change_percent': float(change_percent),
                    'sentiment': 'BULLISH' if change > 0 else 'BEARISH'
                }
        except Exception as e:
            logger.warning(f"Could not fetch Sensex: {str(e)}")
        
        return {'index': 'Sensex', 'value': 0, 'sentiment': 'NEUTRAL'}
    
    def _get_nifty50(self) -> Dict:
        """Get Nifty 50 data"""
        try:
            import yfinance as yf
            nifty = yf.Ticker("^NSEI")
            hist = nifty.history(period='1d')
            
            if not hist.empty:
                change = hist['Close'].iloc[-1] - hist['Open'].iloc[0]
                change_percent = (change / hist['Open'].iloc[0]) * 100
                
                return {
                    'index': 'Nifty 50 (NSE)',
                    'value': float(hist['Close'].iloc[-1]),
                    'change': float(change),
                    'change_percent': float(change_percent),
                    'sentiment': 'BULLISH' if change > 0 else 'BEARISH'
                }
        except Exception as e:
            logger.warning(f"Could not fetch Nifty 50: {str(e)}")
        
        return {'index': 'Nifty 50', 'value': 0, 'sentiment': 'NEUTRAL'}
    
    def _get_nifty_bank(self) -> Dict:
        """Get Nifty Bank data"""
        try:
            import yfinance as yf
            nifty_bank = yf.Ticker("^NSEBANK")
            hist = nifty_bank.history(period='1d')
            
            if not hist.empty:
                change = hist['Close'].iloc[-1] - hist['Open'].iloc[0]
                change_percent = (change / hist['Open'].iloc[0]) * 100
                
                return {
                    'index': 'Nifty Bank (NSE)',
                    'value': float(hist['Close'].iloc[-1]),
                    'change': float(change),
                    'change_percent': float(change_percent),
                    'sector': 'Banking',
                    'sentiment': 'BULLISH' if change > 0 else 'BEARISH'
                }
        except Exception as e:
            logger.warning(f"Could not fetch Nifty Bank: {str(e)}")
        
        return {'index': 'Nifty Bank', 'value': 0, 'sentiment': 'NEUTRAL'}
    
    def _get_market_breadth(self) -> Dict:
        """Get market breadth data"""
        # This is simulated - in production, you'd fetch from API
        return {
            'advancing_stocks': 1250,
            'declining_stocks': 950,
            'unchanged_stocks': 150,
            'breadth_ratio': 1.32,
            'sentiment': 'BULLISH',
            'description': 'More advancers than decliners'
        }
    
    def _neutral_indices(self) -> Dict:
        """Return neutral market data"""
        return {
            'sensex': {'index': 'Sensex', 'sentiment': 'NEUTRAL'},
            'nifty50': {'index': 'Nifty 50', 'sentiment': 'NEUTRAL'},
            'nifty_bank': {'index': 'Nifty Bank', 'sentiment': 'NEUTRAL'},
            'market_breadth': {'sentiment': 'NEUTRAL'}
        }
    
    def get_sector_performance(self, stock_symbol: str) -> Dict:
        """Get sector performance"""
        # Map stocks to sectors
        sector_map = {
            'RELIANCE': 'Energy',
            'TCS': 'IT',
            'INFY': 'IT',
            'WIPRO': 'IT',
            'HDFC': 'Banking',
            'ICICIBANK': 'Banking',
            'KOTAKBANK': 'Banking',
            'MARUTI': 'Automotive',
            'ASIANPAINT': 'Paints',
            'SUNPHARMA': 'Pharma',
            'BAJAJFINSV': 'Finance'
        }
        
        sector = sector_map.get(stock_symbol, 'Unknown')
        
        # Simulated sector performance
        sector_data = {
            'IT': 2.5,
            'Banking': 1.8,
            'Energy': -0.5,
            'Automotive': 1.2,
            'Pharma': 0.8,
            'Paints': 2.0,
            'Finance': 1.5
        }
        
        change_percent = sector_data.get(sector, 0)
        
        if change_percent > 1:
            sentiment = 'STRONG'
        elif change_percent > 0:
            sentiment = 'POSITIVE'
        elif change_percent > -1:
            sentiment = 'NEGATIVE'
        else:
            sentiment = 'STRONG NEGATIVE'
        
        return {
            'sector': sector,
            'change_percent': change_percent,
            'sentiment': sentiment,
            'description': f'Sector is {sentiment} with {change_percent:.2f}% change'
        }