import pandas as pd
import numpy as np
import logging
from typing import Tuple, Dict
from textblob import TextBlob
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')


class SentimentAnalyzer:
    """Analyze market sentiment for stock predictions"""
    
    def __init__(self):
        """Initialize sentiment analyzer"""
        self.sia = SentimentIntensityAnalyzer()
    
    def analyze_price_sentiment(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze sentiment based on price movements
        
        Args:
            data: Historical price data
        
        Returns:
            DataFrame with sentiment scores
        """
        try:
            data_copy = data.copy()
            
            # Calculate sentiment based on price action
            daily_changes = data_copy['Daily_Change_Percent'].values
            
            # Positive sentiment for upward movement, negative for downward
            sentiment_scores = []
            for change in daily_changes:
                if change > 2:
                    sentiment = 0.8  # Strong positive
                elif change > 0:
                    sentiment = 0.4  # Mild positive
                elif change > -2:
                    sentiment = -0.4  # Mild negative
                else:
                    sentiment = -0.8  # Strong negative
                sentiment_scores.append(sentiment)
            
            data_copy['Price_Sentiment'] = sentiment_scores
            
            # Calculate momentum sentiment
            momentum_20 = data_copy['Close'].rolling(window=20).apply(
                lambda x: (x.iloc[-1] - x.iloc[0]) / x.iloc[0]
            )
            data_copy['Momentum_Sentiment'] = np.where(momentum_20 > 0, 0.5, -0.5)
            
            # Volume sentiment
            avg_volume = data_copy['Volume'].rolling(window=20).mean()
            volume_ratio = data_copy['Volume'] / avg_volume
            data_copy['Volume_Sentiment'] = np.where(volume_ratio > 1.2, 0.3, np.where(volume_ratio < 0.8, -0.3, 0))
            
            # Combine sentiments
            data_copy['Overall_Sentiment'] = (
                data_copy['Price_Sentiment'] * 0.5 +
                data_copy['Momentum_Sentiment'] * 0.3 +
                data_copy['Volume_Sentiment'] * 0.2
            )
            
            logger.info("Sentiment analysis completed")
            return data_copy
        
        except Exception as e:
            logger.error(f"Error analyzing sentiment: {str(e)}")
            return data
    
    def get_sentiment_summary(self, data: pd.DataFrame) -> Dict:
        """
        Get overall sentiment summary
        
        Args:
            data: Data with sentiment scores
        
        Returns:
            Dictionary with sentiment summary
        """
        try:
            if 'Overall_Sentiment' not in data.columns:
                return {'sentiment': 'NEUTRAL', 'score': 0.0}
            
            recent_sentiment = data['Overall_Sentiment'].tail(10).mean()
            
            if recent_sentiment > 0.5:
                sentiment_label = 'VERY POSITIVE'
            elif recent_sentiment > 0.2:
                sentiment_label = 'POSITIVE'
            elif recent_sentiment > -0.2:
                sentiment_label = 'NEUTRAL'
            elif recent_sentiment > -0.5:
                sentiment_label = 'NEGATIVE'
            else:
                sentiment_label = 'VERY NEGATIVE'
            
            return {
                'sentiment': sentiment_label,
                'score': float(recent_sentiment),
                'trend': 'Improving' if data['Overall_Sentiment'].iloc[-5:].mean() > data['Overall_Sentiment'].iloc[-10:-5].mean() else 'Declining'
            }
        
        except Exception as e:
            logger.error(f"Error getting sentiment summary: {str(e)}")
            return {'sentiment': 'NEUTRAL', 'score': 0.0, 'trend': 'Unknown'}