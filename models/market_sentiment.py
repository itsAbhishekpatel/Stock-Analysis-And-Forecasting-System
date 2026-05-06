import pandas as pd
import numpy as np
import logging
from typing import Dict
from datetime import datetime, timedelta
import requests

logger = logging.getLogger(__name__)


class MarketSentimentAnalyzer:
    """Analyze market sentiment using multiple indicators"""
    
    def __init__(self):
        """Initialize sentiment analyzer"""
        self.sentiment_cache = {}
    
    def analyze_market_sentiment(self, symbol: str, data: pd.DataFrame) -> Dict:
        """
        Comprehensive market sentiment analysis
        
        Args:
            symbol: Stock symbol
            data: Historical price data
        
        Returns:
            Dictionary with sentiment metrics
        """
        try:
            sentiment = {}
            
            # Price action sentiment
            sentiment['price_action'] = self._analyze_price_action(data)
            
            # Volume sentiment
            sentiment['volume'] = self._analyze_volume(data)
            
            # Momentum sentiment
            sentiment['momentum'] = self._analyze_momentum(data)
            
            # Volatility sentiment
            sentiment['volatility'] = self._analyze_volatility(data)
            
            # Trend sentiment
            sentiment['trend'] = self._analyze_trend(data)
            
            # Technical indicators sentiment
            sentiment['technical'] = self._analyze_technical_indicators(data)
            
            # Overall sentiment
            sentiment['overall'] = self._calculate_overall_sentiment(sentiment)
            
            logger.info(f"Market sentiment analysis completed for {symbol}")
            return sentiment
        
        except Exception as e:
            logger.error(f"Error analyzing market sentiment: {str(e)}")
            return self._neutral_sentiment()
    
    def _analyze_price_action(self, data: pd.DataFrame) -> Dict:
        """Analyze price action"""
        recent_changes = data['Daily_Change_Percent'].tail(10).values
        
        up_days = len([x for x in recent_changes if x > 0])
        down_days = len([x for x in recent_changes if x < 0])
        
        avg_gain = np.mean([x for x in recent_changes if x > 0]) if up_days > 0 else 0
        avg_loss = abs(np.mean([x for x in recent_changes if x < 0])) if down_days > 0 else 0
        
        # Strength ratio
        strength = avg_gain / (avg_loss + 0.01)
        
        # Win rate
        win_rate = up_days / len(recent_changes) if len(recent_changes) > 0 else 0
        
        # Determine sentiment
        if strength > 2 and win_rate > 0.6:
            sentiment_label = 'VERY BULLISH'
            score = 0.9
        elif strength > 1 or win_rate > 0.5:
            sentiment_label = 'BULLISH'
            score = 0.6
        elif strength > 0.5 or win_rate > 0.3:
            sentiment_label = 'NEUTRAL'
            score = 0.0
        elif strength > 0.2:
            sentiment_label = 'BEARISH'
            score = -0.6
        else:
            sentiment_label = 'VERY BEARISH'
            score = -0.9
        
        return {
            'sentiment': sentiment_label,
            'score': score,
            'up_days': int(up_days),
            'down_days': int(down_days),
            'avg_gain': float(avg_gain),
            'avg_loss': float(avg_loss),
            'win_rate': float(win_rate)
        }
    
    def _analyze_volume(self, data: pd.DataFrame) -> Dict:
        """Analyze volume sentiment"""
        recent_volume = data['Volume'].tail(20).values
        recent_changes = data['Daily_Change_Percent'].tail(20).values
        
        avg_volume = np.mean(recent_volume)
        current_volume = recent_volume[-1]
        volume_ratio = current_volume / (avg_volume + 1)
        
        # Volume confirmation
        last_change = recent_changes[-1]
        last_volume = recent_volume[-1]
        
        if volume_ratio > 1.2 and last_change > 0:
            sentiment_label = 'STRONG BUY VOLUME'
            score = 0.8
        elif volume_ratio > 1.2:
            sentiment_label = 'STRONG SELL VOLUME'
            score = -0.8
        elif volume_ratio > 0.8:
            sentiment_label = 'NORMAL VOLUME'
            score = 0.0
        else:
            sentiment_label = 'WEAK VOLUME'
            score = -0.3
        
        return {
            'sentiment': sentiment_label,
            'score': score,
            'current_volume': float(current_volume),
            'avg_volume': float(avg_volume),
            'volume_ratio': float(volume_ratio)
        }
    
    def _analyze_momentum(self, data: pd.DataFrame) -> Dict:
        """Analyze momentum"""
        rsi = data['RSI'].iloc[-1] if 'RSI' in data.columns else 50
        macd = data['MACD'].iloc[-1] if 'MACD' in data.columns else 0
        signal = data['Signal_Line'].iloc[-1] if 'Signal_Line' in data.columns else 0
        
        # RSI sentiment
        if rsi > 70:
            rsi_sentiment = 'OVERBOUGHT'
            rsi_score = -0.5
        elif rsi > 50:
            rsi_sentiment = 'BULLISH'
            rsi_score = 0.5
        elif rsi > 30:
            rsi_sentiment = 'BEARISH'
            rsi_score = -0.5
        else:
            rsi_sentiment = 'OVERSOLD'
            rsi_score = 0.5
        
        # MACD sentiment
        if macd > signal:
            macd_sentiment = 'BULLISH'
            macd_score = 0.6
        else:
            macd_sentiment = 'BEARISH'
            macd_score = -0.6
        
        combined_score = (rsi_score + macd_score) / 2
        
        return {
            'rsi': {
                'value': float(rsi),
                'sentiment': rsi_sentiment,
                'score': rsi_score
            },
            'macd': {
                'value': float(macd),
                'sentiment': macd_sentiment,
                'score': macd_score
            },
            'combined_score': combined_score
        }
    
    def _analyze_volatility(self, data: pd.DataFrame) -> Dict:
        """Analyze volatility"""
        recent_changes = data['Daily_Change_Percent'].tail(20).values
        volatility = np.std(recent_changes)
        historical_volatility = np.std(data['Daily_Change_Percent'].tail(60).values)
        
        volatility_ratio = volatility / (historical_volatility + 0.01)
        
        if volatility_ratio > 1.5:
            sentiment_label = 'HIGH VOLATILITY'
            score = -0.5
        elif volatility_ratio > 1:
            sentiment_label = 'INCREASING VOLATILITY'
            score = 0.0
        else:
            sentiment_label = 'STABLE'
            score = 0.3
        
        return {
            'sentiment': sentiment_label,
            'current_volatility': float(volatility),
            'historical_volatility': float(historical_volatility),
            'volatility_ratio': float(volatility_ratio),
            'score': score
        }
    
    def _analyze_trend(self, data: pd.DataFrame) -> Dict:
        """Analyze trend direction"""
        ma_20 = data['MA_20'].iloc[-1] if 'MA_20' in data.columns else data['Close'].iloc[-1]
        ma_50 = data['MA_50'].iloc[-1] if 'MA_50' in data.columns else data['Close'].iloc[-1]
        current_price = data['Close'].iloc[-1]
        
        # Trend analysis
        if current_price > ma_20 > ma_50:
            trend = 'STRONG UPTREND'
            score = 0.9
        elif current_price > ma_20:
            trend = 'UPTREND'
            score = 0.6
        elif current_price < ma_20 < ma_50:
            trend = 'STRONG DOWNTREND'
            score = -0.9
        elif current_price < ma_20:
            trend = 'DOWNTREND'
            score = -0.6
        else:
            trend = 'SIDEWAYS'
            score = 0.0
        
        # Support and resistance
        support = data['Low'].rolling(window=20).min().iloc[-1]
        resistance = data['High'].rolling(window=20).max().iloc[-1]
        
        return {
            'trend': trend,
            'score': score,
            'current_price': float(current_price),
            'support': float(support),
            'resistance': float(resistance),
            'distance_to_support': float((current_price - support) / support * 100),
            'distance_to_resistance': float((resistance - current_price) / resistance * 100)
        }
    
    def _analyze_technical_indicators(self, data: pd.DataFrame) -> Dict:
        """Analyze technical indicators"""
        indicators = {}
        
        # Bollinger Bands
        if 'BB_Upper' in data.columns and 'BB_Lower' in data.columns:
            current_price = data['Close'].iloc[-1]
            bb_upper = data['BB_Upper'].iloc[-1]
            bb_lower = data['BB_Lower'].iloc[-1]
            bb_position = (current_price - bb_lower) / (bb_upper - bb_lower)
            
            if bb_position > 0.8:
                bb_sentiment = 'NEAR UPPER BAND (Overbought)'
            elif bb_position < 0.2:
                bb_sentiment = 'NEAR LOWER BAND (Oversold)'
            else:
                bb_sentiment = 'MIDDLE RANGE'
            
            indicators['bollinger_bands'] = {
                'position': float(bb_position),
                'sentiment': bb_sentiment
            }
        
        # Stochastic
        if 'Stochastic_K' in data.columns:
            stoch_k = data['Stochastic_K'].iloc[-1]
            
            if stoch_k > 80:
                stoch_sentiment = 'OVERBOUGHT'
            elif stoch_k < 20:
                stoch_sentiment = 'OVERSOLD'
            else:
                stoch_sentiment = 'NORMAL'
            
            indicators['stochastic'] = {
                'k_value': float(stoch_k),
                'sentiment': stoch_sentiment
            }
        
        return indicators
    
    def _calculate_overall_sentiment(self, sentiment: Dict) -> Dict:
        """Calculate overall sentiment score"""
        scores = [
            sentiment['price_action']['score'],
            sentiment['volume']['score'],
            sentiment['momentum']['combined_score'],
            sentiment['volatility']['score'],
            sentiment['trend']['score']
        ]
        
        overall_score = np.mean(scores)
        
        if overall_score > 0.6:
            overall_label = 'VERY BULLISH'
        elif overall_score > 0.2:
            overall_label = 'BULLISH'
        elif overall_score > -0.2:
            overall_label = 'NEUTRAL'
        elif overall_score > -0.6:
            overall_label = 'BEARISH'
        else:
            overall_label = 'VERY BEARISH'
        
        return {
            'sentiment': overall_label,
            'score': float(overall_score),
            'component_scores': {
                'price_action': sentiment['price_action']['score'],
                'volume': sentiment['volume']['score'],
                'momentum': sentiment['momentum']['combined_score'],
                'volatility': sentiment['volatility']['score'],
                'trend': sentiment['trend']['score']
            }
        }
    
    def _neutral_sentiment(self) -> Dict:
        """Return neutral sentiment"""
        return {
            'price_action': {'sentiment': 'NEUTRAL', 'score': 0.0},
            'volume': {'sentiment': 'NEUTRAL', 'score': 0.0},
            'momentum': {'combined_score': 0.0},
            'volatility': {'sentiment': 'NEUTRAL', 'score': 0.0},
            'trend': {'sentiment': 'SIDEWAYS', 'score': 0.0},
            'overall': {'sentiment': 'NEUTRAL', 'score': 0.0}
        }