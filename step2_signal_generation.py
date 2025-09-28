import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class MomentumSignalGenerator:
    """
    Generates multi-factor momentum signals for trading strategy
    """
    
    def __init__(self, benchmark_symbol='SPY'):
        self.benchmark_symbol = benchmark_symbol
        self.signal_weights = {
            'price_momentum': 0.30,      # Pure price momentum
            'risk_adjusted_momentum': 0.25,  # Sharpe-based momentum
            'relative_strength': 0.25,   # Relative to benchmark
            'trend_consistency': 0.20    # Consistency of positive returns
        }
    
    def calculate_price_momentum(self, returns_data):
        """
        Calculate multi-timeframe price momentum scores
        
        Parameters:
        returns_data (dict): Dictionary of return DataFrames from pipeline
        
        Returns:
        DataFrame: Price momentum scores for each symbol
        """
        print("Calculating price momentum signals...")
        
        # Get the different period returns
        returns_3m = returns_data['returns_3m']
        returns_6m = returns_data['returns_6m'] 
        returns_12m = returns_data['returns_12m']
        
        # Weight different timeframes (emphasize medium-term momentum)
        momentum_3m = returns_3m.rank(axis=1, pct=True)  # Cross-sectional rank
        momentum_6m = returns_6m.rank(axis=1, pct=True)
        momentum_12m = returns_12m.rank(axis=1, pct=True)
        
        # Composite momentum score (weighted average)
        price_momentum = (0.2 * momentum_3m + 
                         0.5 * momentum_6m + 
                         0.3 * momentum_12m)
        
        return price_momentum
    
    def calculate_risk_adjusted_momentum(self, returns_data, lookback_days=126):
        """
        Calculate risk-adjusted momentum using rolling Sharpe ratios
        
        Parameters:
        returns_data (dict): Dictionary of return DataFrames
        lookback_days (int): Rolling window for Sharpe calculation
        
        Returns:
        DataFrame: Risk-adjusted momentum scores
        """
        print("Calculating risk-adjusted momentum...")
        
        daily_returns = returns_data['daily_returns']
        
        # Calculate rolling Sharpe ratios (assuming risk-free rate = 0 for simplicity)
        rolling_mean = daily_returns.rolling(lookback_days).mean() * 252  # Annualized return
        rolling_std = daily_returns.rolling(lookback_days).std() * np.sqrt(252)  # Annualized vol
        
        rolling_sharpe = rolling_mean / rolling_std
        rolling_sharpe = rolling_sharpe.replace([np.inf, -np.inf], np.nan)
        
        # Convert to cross-sectional ranks
        risk_adj_momentum = rolling_sharpe.rank(axis=1, pct=True)
        
        return risk_adj_momentum
    
    def calculate_relative_strength(self, close_prices):
        """
        Calculate relative strength vs benchmark
        
        Parameters:
        close_prices (DataFrame): Close prices for all symbols
        
        Returns:
        DataFrame: Relative strength scores
        """
        print("Calculating relative strength vs benchmark...")
        
        if self.benchmark_symbol not in close_prices.columns:
            print(f"Warning: Benchmark {self.benchmark_symbol} not in data, using SPY")
            benchmark_symbol = 'SPY' if 'SPY' in close_prices.columns else close_prices.columns[0]
        else:
            benchmark_symbol = self.benchmark_symbol
        
        benchmark_returns = close_prices[benchmark_symbol].pct_change()
        
        # Calculate rolling relative strength (6-month window)
        relative_strength = pd.DataFrame(index=close_prices.index, columns=close_prices.columns)
        
        for symbol in close_prices.columns:
            if symbol == benchmark_symbol:
                relative_strength[symbol] = 0.5  # Neutral score for benchmark
                continue
                
            symbol_returns = close_prices[symbol].pct_change()
            
            # Calculate rolling correlation and relative performance
            rolling_corr = symbol_returns.rolling(126).corr(benchmark_returns)
            rolling_beta = (symbol_returns.rolling(126).cov(benchmark_returns) / 
                           benchmark_returns.rolling(126).var())
            
            # Relative strength = excess return adjusted for systematic risk
            symbol_6m_ret = close_prices[symbol].pct_change(126)
            benchmark_6m_ret = close_prices[benchmark_symbol].pct_change(126)
            
            excess_return = symbol_6m_ret - benchmark_6m_ret
            relative_strength[symbol] = excess_return
        
        # Convert to cross-sectional ranks
        relative_strength_ranks = relative_strength.rank(axis=1, pct=True)
        
        return relative_strength_ranks
    
    def calculate_trend_consistency(self, returns_data, lookback_days=63):
        """
        Calculate trend consistency (what % of recent days were positive)
        
        Parameters:
        returns_data (dict): Dictionary of return DataFrames
        lookback_days (int): Lookback window for consistency calculation
        
        Returns:
        DataFrame: Trend consistency scores
        """
        print("Calculating trend consistency...")
        
        daily_returns = returns_data['daily_returns']
        
        # Calculate rolling percentage of positive return days
        positive_days = (daily_returns > 0).astype(int)
        trend_consistency = positive_days.rolling(lookback_days).mean()
        
        # Convert to cross-sectional ranks
        consistency_ranks = trend_consistency.rank(axis=1, pct=True)
        
        return consistency_ranks
    
    def generate_composite_signals(self, returns_data, close_prices):
        """
        Generate composite momentum signals combining all factors
        
        Parameters:
        returns_data (dict): Dictionary of return DataFrames
        close_prices (DataFrame): Close prices
        
        Returns:
        DataFrame: Composite signal scores (0-1 scale)
        """
        print("\n=== Generating Composite Momentum Signals ===")
        
        # Calculate individual signal components
        price_mom = self.calculate_price_momentum(returns_data)
        risk_adj_mom = self.calculate_risk_adjusted_momentum(returns_data)
        rel_strength = self.calculate_relative_strength(close_prices)
        trend_consistency = self.calculate_trend_consistency(returns_data)
        
        # Align all signals to same dates (remove NaN periods)
        common_dates = (price_mom.dropna().index
                       .intersection(risk_adj_mom.dropna().index)
                       .intersection(rel_strength.dropna().index)
                       .intersection(trend_consistency.dropna().index))
        
        print(f"Signal calculation period: {common_dates[0].date()} to {common_dates[-1].date()}")
        
        # Align all signals
        price_mom = price_mom.loc[common_dates]
        risk_adj_mom = risk_adj_mom.loc[common_dates]
        rel_strength = rel_strength.loc[common_dates]
        trend_consistency = trend_consistency.loc[common_dates]
        
        # Calculate composite signal using weighted average
        composite_signal = (self.signal_weights['price_momentum'] * price_mom +
                           self.signal_weights['risk_adjusted_momentum'] * risk_adj_mom +
                           self.signal_weights['relative_strength'] * rel_strength +
                           self.signal_weights['trend_consistency'] * trend_consistency)
        
        # Create signal summary dictionary (Panel is deprecated)
        signal_components = {
            'price_momentum': price_mom,
            'risk_adjusted_momentum': risk_adj_mom,
            'relative_strength': rel_strength,
            'trend_consistency': trend_consistency,
            'composite_signal': composite_signal
        }

        
        print("Signal generation complete!")
        return composite_signal, signal_components
    
    def get_current_rankings(self, composite_signal, top_n=5):
        """
        Get current top-ranked symbols based on composite signal
        
        Parameters:
        composite_signal (DataFrame): Composite momentum signals
        top_n (int): Number of top symbols to return
        
        Returns:
        DataFrame: Current rankings with scores
        """
        if composite_signal.empty:
            return pd.DataFrame()
        
        # Get most recent signal values
        latest_signals = composite_signal.iloc[-1].dropna().sort_values(ascending=False)
        
        # Create ranking DataFrame
        rankings = pd.DataFrame({
            'Symbol': latest_signals.index,
            'Signal_Score': latest_signals.values,
            'Rank': range(1, len(latest_signals) + 1)
        })
        
        print(f"\n=== Current Top {top_n} Rankings ===")
        print(rankings.head(top_n).round(4))
        
        return rankings.head(top_n)
    
    def analyze_signal_stability(self, signal_components, days_back=30):
        """
        Analyze how stable the signals have been over recent period
        
        Parameters:
        signal_components (Panel): All signal components
        days_back (int): Number of days to analyze
        
        Returns:
        DataFrame: Signal stability metrics
        """
        print(f"\nAnalyzing signal stability over last {days_back} days...")
        
        composite_signal = signal_components['composite_signal']
        recent_signals = composite_signal.tail(days_back)
        
        stability_metrics = pd.DataFrame(index=recent_signals.columns)
        
        # Calculate signal volatility (lower = more stable)
        stability_metrics['signal_volatility'] = recent_signals.std()
        
        # Calculate rank correlation stability
        rank_correlations = []
        for i in range(1, min(days_back, len(recent_signals))):
            corr = stats.spearmanr(recent_signals.iloc[-1].dropna(), 
                                 recent_signals.iloc[-1-i].dropna())[0]
            rank_correlations.append(corr)
        
        avg_rank_correlation = np.mean(rank_correlations) if rank_correlations else np.nan
        
        print(f"Average rank correlation over {days_back} days: {avg_rank_correlation:.3f}")
        print(f"Signal volatility range: {stability_metrics['signal_volatility'].min():.3f} - {stability_metrics['signal_volatility'].max():.3f}")
        
        return stability_metrics, avg_rank_correlation

# Example usage combining with Step 1
if __name__ == "__main__":
    # This would typically import from step 1
    # from trading_data_pipeline import TradingDataPipeline
    
    print("=== Testing Signal Generation Pipeline ===")
    
    # Initialize both pipeline and signal generator
    data_pipeline = TradingDataPipeline()
    signal_generator = MomentumSignalGenerator()
    
    # Get data using Step 1 pipeline
    test_symbols = ['SPY', 'QQQ', 'IWM', 'TLT', 'GLD', 'VNQ']
    raw_data, returns_data, close_prices, quality_report = data_pipeline.get_market_data(
        symbols=test_symbols, 
        period='3y'
    )
    
    if raw_data is not None:
        # Generate signals using Step 2
        composite_signal, signal_components = signal_generator.generate_composite_signals(
            returns_data, close_prices
        )
        
        # Get current top picks
        top_picks = signal_generator.get_current_rankings(composite_signal, top_n=3)
        
        # Analyze signal stability
        stability_metrics, rank_corr = signal_generator.analyze_signal_stability(
            signal_components, days_back=20
        )
        
        print(f"\n=== Signal Generation Summary ===")
        print(f"Signals calculated for: {len(composite_signal.columns)} symbols")
        print(f"Signal history length: {len(composite_signal)} days")
        print(f"Current top 3 picks: {list(top_picks['Symbol'].values)}")
        print(f"Signal stability (rank correlation): {rank_corr:.3f}")
        
    else:
        print("Signal generation failed - no valid data from pipeline")