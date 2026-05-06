from flask import Flask, render_template, request, jsonify
from services.data_fetcher import StockDataFetcher
from services.data_processor import DataProcessor
from models.stock_predictor import StockPredictor
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config.from_object('config.Config')

# Initialize services
data_fetcher = StockDataFetcher()
data_processor = DataProcessor()
predictor = StockPredictor()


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
    """
    API endpoint to fetch stock data
    Args:
        symbol: Stock symbol (e.g., 'RELIANCE', 'TCS')
    """
    try:
        symbol = symbol.upper()
        logger.info(f"Fetching data for symbol: {symbol}")
        
        # Fetch historical data
        historical_data = data_fetcher.fetch_historical_data(symbol)
        
        if historical_data is None or historical_data.empty:
            return jsonify({
                'error': f'No data found for symbol: {symbol}'
            }), 404
        
        # Process data
        processed_data = data_processor.process_data(historical_data)
        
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
            'timestamp': str(processed_data.index[-1])
        }
        
        return jsonify({
            'status': 'success',
            'data': processed_data.to_dict(orient='records'),
            'stats': stats
        })
    
    except Exception as e:
        logger.error(f"Error fetching stock data: {str(e)}")
        return jsonify({
            'error': f'Error fetching stock data: {str(e)}'
        }), 500


@app.route('/api/predict/<symbol>')
def predict_stock(symbol):
    """
    API endpoint to predict stock price
    Args:
        symbol: Stock symbol
    """
    try:
        symbol = symbol.upper()
        periods = request.args.get('periods', 30, type=int)  # Default 30 days
        
        logger.info(f"Predicting data for symbol: {symbol} for {periods} periods")
        
        # Fetch and process data
        historical_data = data_fetcher.fetch_historical_data(symbol)
        if historical_data is None or historical_data.empty:
            return jsonify({
                'error': f'No data found for symbol: {symbol}'
            }), 404
        
        processed_data = data_processor.process_data(historical_data)
        
        # Generate predictions
        predictions = predictor.predict(processed_data, periods=periods)
        
        return jsonify({
            'status': 'success',
            'symbol': symbol,
            'predictions': predictions.to_dict(orient='records')
        })
    
    except Exception as e:
        logger.error(f"Error predicting stock: {str(e)}")
        return jsonify({
            'error': f'Error predicting stock: {str(e)}'
        }), 500


@app.route('/api/search', methods=['GET'])
def search_stocks():
    """
    Search endpoint for stock autocomplete
    """
    try:
        query = request.args.get('q', '').upper()
        
        if not query or len(query) < 1:
            return jsonify({'results': []})
        
        # Get list of available stocks
        available_stocks = data_fetcher.get_available_stocks()
        
        # Filter based on query
        results = [s for s in available_stocks if query in s][:10]
        
        return jsonify({'results': results})
    
    except Exception as e:
        logger.error(f"Error searching stocks: {str(e)}")
        return jsonify({
            'error': f'Error searching stocks: {str(e)}'
        }), 500


@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat()
    })


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Page not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)