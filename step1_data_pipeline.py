import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class TradingDataPipeline:
    """
    Data pipeline for acquiring and processing financial market data
    """
    
    def __init__(self):
        # Default universe of liquid ETFs for our strategy
        self.default_universe = [
            'SPY',   # S&P 500
            'QQQ',   # NASDAQ 100
            'IWM',   # Russell 2000
            'EFA',   # EAFE International
            'EEM',   # Emerging Markets
            'TLT',   # 20+ Year Treasury
            'GLD',   # Gold
            'VNQ',   # Real Estate
            'XLF',   # Financial Sector
            'XLK',   # Technology Sector
            'XLE',   # Energy Sector
            'XLV',   # Healthcare Sector
        ]
        
        self.data_cache = {}
        
    def fetch_price_data(self, symbols=None, period='5y', interval='1d'):
        """
        Fetch historical price data for given symbols
        
        Parameters:
        symbols (list): List of ticker symbols (default: self.default_universe)
        period (str): Time period ('1y', '2y', '5y', '10y', 'max')
        interval (str): Data interval ('1d', '1wk', '1mo')
        
        Returns:
        pandas.DataFrame: Multi-index DataFrame with OHLCV data
        """
        if symbols is None:
            symbols = self.default_universe
            
        print(f"Fetching data for {len(symbols)} symbols over {period} period...")
        
        try:
            # Fetch data for all symbols at once
            data = yf.download(symbols, period=period, interval=interval, 
                             group_by='ticker', auto_adjust=True, prepost=True)
            
            if len(symbols) == 1:
                # yfinance returns different structure for single symbol
                symbol = symbols[0]
                data = pd.DataFrame({symbol: data}).T
                data = data.swaplevel(0, 1, axis=1)
            
            print(f"Successfully fetched data from {data.index[0].date()} to {data.index[-1].date()}")
            return data
            
        except Exception as e:
            print(f"Error fetching data: {str(e)}")
            return None
    
    def clean_and_validate_data(self, data):
        """
        Clean and validate the fetched data
        
        Parameters:
        data (DataFrame): Raw price data from yfinance
        
        Returns:
        DataFrame: Cleaned price data
        dict: Data quality report
        """
        print("Cleaning and validating data...")
        
        # Initialize quality report
        quality_report = {
            'symbols_processed': [],
            'symbols_removed': [],
            'date_range': None,
            'missing_data_pct': {},
            'total_observations': 0
        }
        
        if data is None or data.empty:
            print("No data to clean")
            return None, quality_report
        
        cleaned_data = data.copy()
        symbols = data.columns.get_level_values(0).unique()
        
        for symbol in symbols:
            try:
                symbol_data = data[symbol]
                
                # Check if we have the required columns
                required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
                missing_cols = [col for col in required_cols if col not in symbol_data.columns]
                
                if missing_cols:
                    print(f"Warning: {symbol} missing columns: {missing_cols}")
                    cleaned_data = cleaned_data.drop(symbol, axis=1, level=0)
                    quality_report['symbols_removed'].append(symbol)
                    continue
                
                # Calculate missing data percentage
                close_data = symbol_data['Close']
                missing_pct = (close_data.isna().sum() / len(close_data)) * 100
                quality_report['missing_data_pct'][symbol] = missing_pct
                
                # Remove symbols with > 5% missing data
                if missing_pct > 5:
                    print(f"Removing {symbol}: {missing_pct:.1f}% missing data")
                    cleaned_data = cleaned_data.drop(symbol, axis=1, level=0)
                    quality_report['symbols_removed'].append(symbol)
                    continue
                
                # Forward fill small gaps (max 3 days)
                cleaned_data[symbol] = cleaned_data[symbol].fillna(method='ffill', limit=3)
                
                # Remove any remaining NaN rows
                cleaned_data[symbol] = cleaned_data[symbol].dropna()
                
                quality_report['symbols_processed'].append(symbol)
                
            except Exception as e:
                print(f"Error processing {symbol}: {str(e)}")
                quality_report['symbols_removed'].append(symbol)
                continue
        
        # Remove any dates where all symbols have NaN
        cleaned_data = cleaned_data.dropna(how='all')
        
        # Update quality report
        if not cleaned_data.empty:
            quality_report['date_range'] = (cleaned_data.index[0].date(), 
                                          cleaned_data.index[-1].date())
            quality_report['total_observations'] = len(cleaned_data)
        
        print(f"Data cleaning complete:")
        print(f"  - Symbols processed: {len(quality_report['symbols_processed'])}")
        print(f"  - Symbols removed: {len(quality_report['symbols_removed'])}")
        print(f"  - Date range: {quality_report['date_range']}")
        
        return cleaned_data, quality_report
    
    def calculate_returns(self, data):
        """
        Calculate various return metrics for the cleaned data
        
        Parameters:
        data (DataFrame): Cleaned price data
        
        Returns:
        dict: Dictionary containing different return calculations
        """
        print("Calculating return metrics...")
        
        returns_data = {}
        symbols = data.columns.get_level_values(0).unique()
        
        # Extract close prices for all symbols
        close_prices = pd.DataFrame()
        for symbol in symbols:
            close_prices[symbol] = data[symbol]['Close']
        
        # Calculate daily returns
        returns_data['daily_returns'] = close_prices.pct_change().dropna()
        
        # Calculate cumulative returns
        returns_data['cumulative_returns'] = (1 + returns_data['daily_returns']).cumprod()
        
        # Calculate rolling returns for different periods
        returns_data['returns_1m'] = close_prices.pct_change(periods=21)  # ~1 month
        returns_data['returns_3m'] = close_prices.pct_change(periods=63)  # ~3 months
        returns_data['returns_6m'] = close_prices.pct_change(periods=126) # ~6 months
        returns_data['returns_12m'] = close_prices.pct_change(periods=252) # ~12 months
        
        # Calculate rolling volatility (21-day)
        returns_data['volatility_21d'] = returns_data['daily_returns'].rolling(21).std() * np.sqrt(252)
        
        print(f"Return calculations complete for {len(symbols)} symbols")
        return returns_data, close_prices
    
    def get_market_data(self, symbols=None, period='5y'):
        """
        Main method to fetch, clean, and process market data
        
        Parameters:
        symbols (list): List of symbols to fetch
        period (str): Time period for data
        
        Returns:
        tuple: (cleaned_data, returns_data, close_prices, quality_report)
        """
        print("=== Starting Data Pipeline ===")
        
        # Step 1: Fetch raw data
        raw_data = self.fetch_price_data(symbols, period)
        
        # Step 2: Clean and validate
        cleaned_data, quality_report = self.clean_and_validate_data(raw_data)
        
        if cleaned_data is None or cleaned_data.empty:
            print("ERROR: No valid data after cleaning")
            return None, None, None, quality_report
        
        # Step 3: Calculate returns
        returns_data, close_prices = self.calculate_returns(cleaned_data)
        
        print("=== Data Pipeline Complete ===")
        return cleaned_data, returns_data, close_prices, quality_report

# Example usage and testing
if __name__ == "__main__":
    # Initialize the pipeline
    pipeline = TradingDataPipeline()
    
    # Test with a smaller universe first
    test_symbols = ['SPY', 'QQQ', 'TLT', 'GLD']
    
    # Get the data
    raw_data, returns_data, prices, report = pipeline.get_market_data(
        symbols=test_symbols, 
        period='2y'
    )
    
    if raw_data is not None:
        print(f"\n=== Data Summary ===")
        print(f"Symbols: {report['symbols_processed']}")
        print(f"Date range: {report['date_range'][0]} to {report['date_range'][1]}")
        print(f"Total observations: {report['total_observations']}")
        
        print(f"\n=== Recent Prices ===")
        print(prices.tail())
        
        print(f"\n=== Recent 3-Month Returns ===")
        print(returns_data['returns_3m'].tail().round(4))
        
        print(f"\n=== Average Volatility (Annualized) ===")
        print(returns_data['volatility_21d'].mean().round(4))
    else:
        print("Failed to acquire data")