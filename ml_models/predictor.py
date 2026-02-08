"""
Financial Advisor AI - Stock Price Prediction Model
Using TensorFlow for predicting stock market trends
"""

import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import pickle
import os

class StockPredictor:
    def __init__(self, model_path=None):
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.sequence_length = 60
        self.model_path = model_path or 'model.h5'
        
    def prepare_data(self, data):
        """Prepare data for LSTM model"""
        # Handle missing values
        data = data.fillna(method='ffill')
        
        # Use closing prices
        close_prices = data['Close'].values.reshape(-1, 1)
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(close_prices)
        
        # Create sequences
        X, y = [], []
        for i in range(self.sequence_length, len(scaled_data)):
            X.append(scaled_data[i-self.sequence_length:i, 0])
            y.append(scaled_data[i, 0])
        
        return np.array(X), np.array(y)
    
    def build_model(self):
        """Build LSTM model for stock prediction"""
        model = Sequential([
            LSTM(units=50, return_sequences=True, input_shape=(self.sequence_length, 1)),
            Dropout(0.2),
            LSTM(units=50, return_sequences=True),
            Dropout(0.2),
            LSTM(units=50, return_sequences=False),
            Dropout(0.2),
            Dense(units=25),
            Dense(units=1)
        ])
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        self.model = model
        return model
    
    def train(self, data, epochs=50, batch_size=32):
        """Train the model on historical data"""
        X, y = self.prepare_data(data)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Reshape for LSTM [samples, time steps, features]
        X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_val = X_val.reshape(X_val.shape[0], X_val.shape[1], 1)
        
        # Build model if not exists
        if self.model is None:
            self.build_model()
        
        # Early stopping
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_val, y_val),
            callbacks=[early_stop],
            verbose=1
        )
        
        return history
    
    def predict(self, last_sequence):
        """Predict next day price"""
        if self.model is None:
            raise ValueError("Model not trained or loaded!")
        
        # Scale the last sequence
        scaled_sequence = self.scaler.transform(last_sequence.reshape(-1, 1))
        
        # Reshape for prediction [1, sequence_length, 1]
        scaled_sequence = scaled_sequence.reshape(1, self.sequence_length, 1)
        
        # Predict
        prediction = self.model.predict(scaled_sequence, verbose=0)
        
        # Inverse transform
        return self.scaler.inverse_transform(prediction)[0][0]
    
    def get_portfolio_recommendation(self, risk_tolerance, investment_goals):
        """Generate portfolio recommendation based on risk tolerance"""
        allocations = {
            'conservative': {'stocks': 30, 'bonds': 50, 'cash': 20},
            'moderate': {'stocks': 60, 'bonds': 30, 'cash': 10},
            'aggressive': {'stocks': 80, 'bonds': 15, 'cash': 5},
            'very_aggressive': {'stocks': 95, 'bonds': 5, 'cash': 0}
        }
        
        return allocations.get(risk_tolerance, allocations['moderate'])
    
    def analyze_risk(self, portfolio, market_data):
        """Analyze portfolio risk"""
        # Calculate volatility
        returns = market_data['Close'].pct_change().dropna()
        volatility = returns.std() * np.sqrt(252)  # Annualized
        
        # Calculate Sharpe Ratio
        risk_free_rate = 0.05  # 5% risk-free rate
        sharpe_ratio = (returns.mean() - risk_free_rate) / volatility if volatility > 0 else 0
        
        # Value at Risk (VaR) at 95% confidence
        var_95 = np.percentile(returns, 5)
        
        return {
            'volatility': float(volatility),
            'sharpe_ratio': float(sharpe_ratio),
            'var_95': float(var_95),
            'risk_level': 'high' if volatility > 0.3 else 'medium' if volatility > 0.15 else 'low'
        }
    
    def save_model(self):
        """Save model and scaler"""
        self.model.save(self.model_path)
        with open('scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"Model saved to {self.model_path}")
    
    def load_model(self):
        """Load saved model"""
        from tensorflow.keras.models import load_model
        self.model = load_model(self.model_path)
        with open('scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)
        print("Model loaded successfully!")


# Example usage
if __name__ == "__main__":
    # Generate sample data for testing
    dates = pd.date_range(start='2020-01-01', end='2024-01-01', freq='D')
    prices = 100 + np.cumsum(np.random.randn(len(dates))) * 2
    data = pd.DataFrame({'Close': prices}, index=dates)
    
    # Initialize predictor
    predictor = StockPredictor()
    
    # Train model (on sample data)
    print("Training model...")
    history = predictor.train(data, epochs=10, batch_size=32)
    
    # Save model
    predictor.save_model()
    
    # Get portfolio recommendation
    recommendation = predictor.get_portfolio_recommendation('moderate', 'growth')
    print(f"Portfolio Allocation: {recommendation}")
    
    # Analyze risk
    risk_analysis = predictor.analyze_risk({}, data)
    print(f"Risk Analysis: {risk_analysis}")
