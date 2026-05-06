from flask import Flask, render_template, request, jsonify
from services.data_fetcher import StockDataFetcher
from services.data_processor import DataProcessor
from services.market_data import MarketDataFetcher
from models.advanced_predictor import AdvancedPredictor
from models.sentiment_analyzer import SentimentAnalyzer
from models.market_sentiment import MarketSentimentAnalyzer
import logging
from datetime import datetime
import traceback
import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config.from_object('config.Config')

# Initialize services
data_fetcher = StockDataFetcher()
data_processor = DataProcessor()
market_data_fetcher = MarketDataFetcher()
predictor = AdvancedPredictor()
sentiment_analyzer = SentimentAnalyzer()
market_sentiment_analyzer = MarketSentimentAnalyzer()


# ==================== UTILITY FUNCTIONS ====================
def get_period_label(periods: int) -> str:
    """Get label for periods"""
    if periods <= 7:
        return '1 Week'
    elif periods <= 14:
        return '2 Weeks'
    elif periods <= 30:
        return '1 Month'
    elif periods <= 63:
        return '3 Months'
    elif periods <= 126:
        return '6 Months'
    else:
        return '1 Year'


# ==================== ROUTES ====================
@app.route('/')
def index():
    """Home page route"""
    return render_template('index.html')


@app.route('/search')
def search():
    """Search page route"""
    return render_template('search.html')


@app.route('/api/stock/<symbol>')
def get_stock_data(symbol):
    """Fetch stock data with comprehensive analysis"""
    try:
        symbol = symbol.upper().strip()
        logger.info(f"Fetching data for symbol: {symbol}")
        
        # Fetch historical data
        historical_data = data_fetcher.fetch_historical_data(symbol)
        
        if historical_data is None or historical_data.empty:
            logger.warning(f"No data found for {symbol}")
            return jsonify({'error': f'No data found for symbol: {symbol}'}), 404
        
        # Process data
        processed_data = data_processor.process_data(historical_data)
        logger.info(f"Data processed. Shape: {processed_data.shape}")
        
        # Get market sentiment
        market_sentiment = market_sentiment_analyzer.analyze_market_sentiment(symbol, processed_data)
        
        # Get latest statistics
        latest = processed_data.iloc[-1]
        
        stats = {
            'symbol': symbol,
            'current_price': float(latest['Close']),
            'high': float(processed_data['High'].max()),
            'low': float(processed_data['Low'].min()),
            'open': float(latest['Open']),
            'close': float(latest['Close']),
            'volume': float(latest['Volume']),
            'change': float(latest.get('Daily_Change', 0)),
            'change_percent': float(latest.get('Daily_Change_Percent', 0)),
            'rsi': float(latest.get('RSI', 0)) if pd.notna(latest.get('RSI')) else None,
            'macd': float(latest.get('MACD', 0)) if pd.notna(latest.get('MACD')) else None,
            'volatility': float(latest.get('Volatility', 0)) if pd.notna(latest.get('Volatility')) else None,
            'timestamp': str(processed_data.index[-1])
        }
        
        # Convert data to serializable format
        data_list = []
        for idx, row in processed_data.iterrows():
            try:
                data_list.append({
                    'Date': str(idx.date()),
                    'Open': float(row['Open']),
                    'High': float(row['High']),
                    'Low': float(row['Low']),
                    'Close': float(row['Close']),
                    'Volume': float(row['Volume']),
                    'Daily_Change': float(row.get('Daily_Change', 0)),
                    'Daily_Change_Percent': float(row.get('Daily_Change_Percent', 0)),
                    'MA_5': float(row.get('MA_5')) if pd.notna(row.get('MA_5')) else None,
                    'MA_20': float(row.get('MA_20')) if pd.notna(row.get('MA_20')) else None,
                    'RSI': float(row.get('RSI')) if pd.notna(row.get('RSI')) else None,
                })
            except Exception as e:
                logger.error(f"Error processing row {idx}: {str(e)}")
                continue
        
        logger.info(f"Successfully processed {len(data_list)} records for {symbol}")
        
        return jsonify({
            'status': 'success',
            'data': data_list,
            'stats': stats,
            'sentiment': market_sentiment
        })
    
    except Exception as e:
        logger.error(f"Error fetching stock data: {str(e)}", exc_info=True)
        return jsonify({'error': f'Error: {str(e)}'}), 500


@app.route('/api/predict/<symbol>')
def predict_stock(symbol):
    """Predict stock price with multiple models"""
    try:
        symbol = symbol.upper().strip()
        periods = request.args.get('periods', 30, type=int)
        model_type = request.args.get('model', 'ensemble', type=str)
        
        logger.info(f"Prediction request - Symbol: {symbol}, Periods: {periods}, Model: {model_type}")
        
        # Validate inputs
        if periods < 1 or periods > 365:
            periods = 30
        
        if model_type not in ['ensemble', 'random_forest', 'gradient_boosting', 'mlp', 'ridge_regression', 'svr']:
            model_type = 'ensemble'
        
        # Fetch historical data
        logger.info(f"Fetching historical data for {symbol}")
        historical_data = data_fetcher.fetch_historical_data(symbol)
        
        if historical_data is None or historical_data.empty:
            logger.error(f"No data found for {symbol}")
            return jsonify({'error': f'No data found for symbol: {symbol}'}), 404
        
        logger.info(f"Historical data fetched. Shape: {historical_data.shape}")
        
        # Process data
        logger.info("Processing data with technical indicators")
        processed_data = data_processor.process_data(historical_data)
        logger.info(f"Data processed. Shape: {processed_data.shape}")
        
        # Get predictions
        logger.info(f"Generating predictions using {model_type}")
        result = predictor.predict(processed_data, periods=periods, model_type=model_type)
        
        if 'error' in result:
            logger.error(f"Prediction error: {result['error']}")
            return jsonify({'error': result['error']}), 400
        
        predictions_df = result['predictions']
        model_info = result['model_info']
        
        logger.info(f"Predictions generated. Count: {len(predictions_df)}")
        
        # Convert predictions to serializable format
        predictions_list = []
        for idx, row in predictions_df.iterrows():
            try:
                predictions_list.append({
                    'Date': str(row['Date'].date()) if hasattr(row['Date'], 'date') else str(row['Date']),
                    'Predicted_Price': float(row['Predicted_Price']),
                    'Upper_Bound': float(row.get('Upper_Bound', row['Predicted_Price'])),
                    'Lower_Bound': float(row.get('Lower_Bound', row['Predicted_Price'])),
                    'Change': float(row['Change']),
                    'Change_Percent': float(row['Change_Percent'])
                })
            except Exception as e:
                logger.error(f"Error processing prediction row: {str(e)}")
                continue
        
        logger.info(f"Successfully converted {len(predictions_list)} predictions")
        
        # Get period label using the standalone function (NOT self.method)
        period_label = get_period_label(periods)
        
        return jsonify({
            'status': 'success',
            'symbol': symbol,
            'periods': periods,
            'predictions': predictions_list,
            'model_info': model_info,
            'periods_label': period_label,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Error in predict_stock: {str(e)}", exc_info=True)
        logger.error(traceback.format_exc())
        return jsonify({
            'error': f'Server error: {str(e)}',
            'details': traceback.format_exc()
        }), 500


@app.route('/api/search', methods=['GET'])
def search_stocks():
    """Search endpoint for stock autocomplete"""
    try:
        query = request.args.get('q', '').upper().strip()
        
        if not query or len(query) < 1:
            return jsonify({'results': []})
        
        # Get list of available stocks
        available_stocks = data_fetcher.get_available_stocks()
        
        # Filter based on query
        results = [s for s in available_stocks if query in s][:10]
        
        logger.info(f"Search query: {query}, found {len(results)} results")
        
        return jsonify({'results': results})
    
    except Exception as e:
        logger.error(f"Error searching stocks: {str(e)}")
        return jsonify({'error': f'Error: {str(e)}'}), 500


@app.route('/api/market-sentiment')
def get_market_sentiment():
    """Get overall market sentiment"""
    try:
        indices = market_data_fetcher.get_market_indices()
        
        return jsonify({
            'status': 'success',
            'market_data': indices,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Error fetching market sentiment: {str(e)}")
        return jsonify({'error': 'Error fetching market sentiment'}), 500


@app.route('/api/sector-performance/<symbol>')
def get_sector_performance(symbol):
    """Get sector performance for a stock"""
    try:
        sector_data = market_data_fetcher.get_sector_performance(symbol.upper())
        
        return jsonify({
            'status': 'success',
            'sector_data': sector_data
        })
    
    except Exception as e:
        logger.error(f"Error fetching sector performance: {str(e)}")
        return jsonify({'error': 'Error fetching sector performance'}), 500


@app.route('/api/available-models')
def get_available_models():
    """Get list of available prediction models"""
    return jsonify({
        'status': 'success',
        'models': [
            {
                'id': 'ensemble',
                'name': 'Ensemble (Recommended)',
                'description': 'Combines 6 ML models for best accuracy'
            },
            {
                'id': 'random_forest',
                'name': 'Random Forest',
                'description': '150 decision trees'
            },
            {
                'id': 'gradient_boosting',
                'name': 'Gradient Boosting',
                'description': '150 boosted trees'
            },
            {
                'id': 'ridge_regression',
                'name': 'Ridge Regression',
                'description': 'Linear regression with regularization'
            },
            {
                'id': 'mlp',
                'name': 'Neural Network',
                'description': '3-layer neural network'
            },
            {
                'id': 'svr',
                'name': 'Support Vector Regression',
                'description': 'RBF kernel SVR'
            }
        ]
    })


@app.route('/api/prediction-periods')
def get_prediction_periods():
    """Get available prediction periods"""
    return jsonify({
        'status': 'success',
        'periods': [
            {'id': 7, 'label': '1 Week'},
            {'id': 14, 'label': '2 Weeks'},
            {'id': 30, 'label': '1 Month'},
            {'id': 63, 'label': '3 Months'},
            {'id': 126, 'label': '6 Months'},
            {'id': 252, 'label': '1 Year'}
        ]
    })


@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'models_available': ['ensemble', 'random_forest', 'gradient_boosting', 'ridge_regression', 'mlp', 'svr']
    })


# ==================== ERROR HANDLERS ====================
@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    logger.error(f"404 Error: {error}")
    return jsonify({'error': 'Page not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {str(error)}", exc_info=True)
    return jsonify({'error': 'Internal server error', 'details': str(error)}), 500


# ==================== MAIN ====================
if __name__ == '__main__':
    logger.info("Starting Indian Stock Analyzer Flask App")
    logger.info("Server running on http://0.0.0.0:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)