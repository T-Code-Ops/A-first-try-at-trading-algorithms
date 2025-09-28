import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class PortfolioConstructor:
    """
    Constructs portfolios based on momentum signals with risk management
    """
    
    def __init__(self, max_positions=5, min_signal_threshold=0.6, max_position_size=0.3):
        self.max_positions = max_positions
        self.min_signal_threshold = min_signal_threshold  # Only consider top 60%+ signals
        self.max_position_size = max_position_size        # Max 30% in any single position
        self.rebalance_frequency = 21  # Rebalance every ~month (21 trading days)
        
    def calculate_position_sizes(self, signals, volatility_data, target_volatility=0.15):
        """
        Calculate position sizes using risk parity approach
        
        Parameters:
        signals (Series): Current signal scores for each symbol
        volatility_data (Series): Recent volatility for each symbol
        target_volatility (float): Target portfolio volatility (annualized)
        
        Returns:
        Series: Position sizes (weights) for each symbol
        """
        # Filter signals above threshold
        qualified_signals = signals[signals >= self.min_signal_threshold]
        
        if len(qualified_signals) == 0:
            print("Warning: No signals above threshold, using top 3")
            qualified_signals = signals.nlargest(3)
        
        # Limit to max positions
        if len(qualified_signals) > self.max_positions:
            qualified_signals = qualified_signals.nlargest(self.max_positions)
        
        print(f"Selected {len(qualified_signals)} positions: {list(qualified_signals.index)}")
        
        # Get corresponding volatilities
        symbol_vols = volatility_data.loc[qualified_signals.index]
        
        # Handle missing volatility data
        symbol_vols = symbol_vols.fillna(symbol_vols.median())
        symbol_vols = symbol_vols.clip(lower=0.05, upper=0.50)  # Reasonable vol bounds
        
        # Risk parity weights (inverse volatility)
        risk_weights = 1 / symbol_vols
        risk_weights = risk_weights / risk_weights.sum()
        
        # Adjust weights by signal strength
        signal_weights = qualified_signals / qualified_signals.sum()
        
        # Combine risk and signal weights (70% risk parity, 30% signal weighting)
        combined_weights = 0.7 * risk_weights + 0.3 * signal_weights
        
        # Normalize to sum to 1
        combined_weights = combined_weights / combined_weights.sum()
        
        # Apply maximum position size constraint
        combined_weights = np.minimum(combined_weights, self.max_position_size)
        combined_weights = combined_weights / combined_weights.sum()  # Renormalize
        
        # Scale to target volatility
        portfolio_vol = np.sqrt(np.sum((combined_weights * symbol_vols) ** 2))
        vol_scaling = min(1.0, target_volatility / portfolio_vol)
        
        final_weights = combined_weights * vol_scaling
        cash_weight = 1.0 - final_weights.sum()
        
        print(f"Portfolio volatility: {portfolio_vol:.3f}, Target: {target_volatility:.3f}")
        print(f"Volatility scaling: {vol_scaling:.3f}, Cash allocation: {cash_weight:.3f}")
        
        return final_weights, cash_weight
    
    def generate_portfolio_history(self, composite_signals, returns_data, close_prices):
        """
        Generate complete portfolio allocation history with rebalancing
        
        Parameters:
        composite_signals (DataFrame): Historical composite signals
        returns_data (dict): Dictionary of return data
        close_prices (DataFrame): Historical close prices
        
        Returns:
        DataFrame: Portfolio weights over time
        """
        print("\n=== Generating Portfolio History ===")
        
        volatility_data = returns_data['volatility_21d']
        
        # Initialize portfolio weights DataFrame
        portfolio_weights = pd.DataFrame(
            index=composite_signals.index, 
            columns=list(composite_signals.columns) + ['CASH']
        ).fillna(0.0)
        
        # Track rebalancing dates
        rebalance_dates = []
        
        # Start portfolio construction after sufficient signal history
        first_valid_pos = volatility_data.first_valid_index()
        if first_valid_pos is not None:
            first_valid_loc = volatility_data.index.get_loc(first_valid_pos)
            start_idx = max(126, first_valid_loc)
        else:
            start_idx = 126
        
        start_date = composite_signals.index[start_idx]
        
        current_date = start_date
        last_rebalance = None
        
        for i, date in enumerate(composite_signals.index[composite_signals.index >= start_date]):
            
            # Check if it's time to rebalance
            should_rebalance = (last_rebalance is None or 
                              (date - last_rebalance).days >= self.rebalance_frequency)
            
            if should_rebalance:
                # Get current signals and volatility
                current_signals = composite_signals.loc[date].dropna()
                current_vol = volatility_data.loc[date].dropna()
                
                # Calculate new position sizes
                try:
                    new_weights, cash_weight = self.calculate_position_sizes(
                        current_signals, current_vol
                    )
                    
                    # Update portfolio weights
                    portfolio_weights.loc[date] = 0.0  # Reset all weights
                    portfolio_weights.loc[date, new_weights.index] = new_weights
                    portfolio_weights.loc[date, 'CASH'] = cash_weight
                    
                    last_rebalance = date
                    rebalance_dates.append(date)
                    
                    print(f"Rebalanced on {date.date()}: {len(new_weights)} positions")
                    
                except Exception as e:
                    print(f"Rebalancing failed on {date.date()}: {str(e)}")
                    # Carry forward previous weights
                    if i > 0:
                        prev_date = composite_signals.index[composite_signals.index < date][-1]
                        portfolio_weights.loc[date] = portfolio_weights.loc[prev_date]
            
            else:
                # Carry forward previous weights (no rebalancing)
                if i > 0:
                    prev_date = composite_signals.index[composite_signals.index < date][-1]
                    portfolio_weights.loc[date] = portfolio_weights.loc[prev_date]
        
        # Forward fill any remaining NaN values
        portfolio_weights = portfolio_weights.fillna(method='ffill')
        
        print(f"Portfolio construction complete:")
        print(f"  - Rebalancing dates: {len(rebalance_dates)}")
        print(f"  - Portfolio period: {portfolio_weights.first_valid_index().date()} to {portfolio_weights.last_valid_index().date()}")
        
        return portfolio_weights, rebalance_dates
    
    def calculate_portfolio_metrics(self, portfolio_weights, returns_data, close_prices):
        """
        Calculate key portfolio performance and risk metrics
        
        Parameters:
        portfolio_weights (DataFrame): Historical portfolio weights
        returns_data (dict): Dictionary of return data
        close_prices (DataFrame): Close prices
        
        Returns:
        dict: Portfolio performance metrics
        """
        print("\nCalculating portfolio metrics...")
        
        daily_returns = returns_data['daily_returns']
        
        # Align portfolio weights with returns
        common_dates = portfolio_weights.index.intersection(daily_returns.index)
        portfolio_weights = portfolio_weights.loc[common_dates]
        daily_returns = daily_returns.loc[common_dates]
        
        # Calculate portfolio daily returns
        portfolio_returns = pd.Series(index=common_dates, dtype=float)
        
        for date in common_dates:
            weights = portfolio_weights.loc[date]
            returns = daily_returns.loc[date]
            
            # Calculate weighted return (excluding cash)
            asset_weights = weights.drop('CASH', errors='ignore')
            asset_returns = returns.reindex(asset_weights.index, fill_value=0)
            
            portfolio_return = (asset_weights * asset_returns).sum()
            portfolio_returns.loc[date] = portfolio_return
        
        portfolio_returns = portfolio_returns.dropna()
        
        # Calculate performance metrics
        total_return = (1 + portfolio_returns).prod() - 1
        annualized_return = (1 + total_return) ** (252 / len(portfolio_returns)) - 1
        annualized_vol = portfolio_returns.std() * np.sqrt(252)
        sharpe_ratio = annualized_return / annualized_vol if annualized_vol > 0 else 0
        
        # Calculate maximum drawdown
        cumulative_returns = (1 + portfolio_returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Win rate
        win_rate = (portfolio_returns > 0).mean()
        
        # Compare to benchmark (SPY if available)
        benchmark_metrics = {}
        if 'SPY' in daily_returns.columns:
            spy_returns = daily_returns['SPY'].loc[portfolio_returns.index]
            spy_total = (1 + spy_returns).prod() - 1
            spy_annual = (1 + spy_total) ** (252 / len(spy_returns)) - 1
            spy_vol = spy_returns.std() * np.sqrt(252)
            spy_sharpe = spy_annual / spy_vol if spy_vol > 0 else 0
            
            spy_cum = (1 + spy_returns).cumprod()
            spy_running_max = spy_cum.expanding().max()
            spy_dd = (spy_cum - spy_running_max) / spy_running_max
            spy_max_dd = spy_dd.min()
            
            benchmark_metrics = {
                'benchmark_annual_return': spy_annual,
                'benchmark_volatility': spy_vol,
                'benchmark_sharpe': spy_sharpe,
                'benchmark_max_drawdown': spy_max_dd,
                'excess_return': annualized_return - spy_annual,
                'information_ratio': (portfolio_returns - spy_returns).mean() / (portfolio_returns - spy_returns).std() * np.sqrt(252)
            }
        
        metrics = {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'annualized_volatility': annualized_vol,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'total_trades': len(portfolio_weights),
            'avg_positions': portfolio_weights.drop('CASH', axis=1, errors='ignore').gt(0).sum(axis=1).mean(),
            **benchmark_metrics
        }
        
        return metrics, portfolio_returns, cumulative_returns
    
    def print_portfolio_summary(self, metrics, portfolio_weights):
        """
        Print a formatted summary of portfolio performance
        """
        print(f"\n{'='*50}")
        print(f"PORTFOLIO PERFORMANCE SUMMARY")
        print(f"{'='*50}")
        
        print(f"Total Return:           {metrics['total_return']:.2%}")
        print(f"Annualized Return:      {metrics['annualized_return']:.2%}")
        print(f"Annualized Volatility:  {metrics['annualized_volatility']:.2%}")
        print(f"Sharpe Ratio:           {metrics['sharpe_ratio']:.3f}")
        print(f"Maximum Drawdown:       {metrics['max_drawdown']:.2%}")
        print(f"Win Rate:               {metrics['win_rate']:.2%}")
        print(f"Average Positions:      {metrics['avg_positions']:.1f}")
        
        if 'benchmark_annual_return' in metrics:
            print(f"\nBENCHMARK COMPARISON (SPY):")
            print(f"Benchmark Return:       {metrics['benchmark_annual_return']:.2%}")
            print(f"Excess Return:          {metrics['excess_return']:.2%}")
            print(f"Information Ratio:      {metrics['information_ratio']:.3f}")
        
        print(f"\nCURRENT ALLOCATION:")
        current_weights = portfolio_weights.iloc[-1]
        current_weights = current_weights[current_weights > 0.01]  # Show positions > 1%
        for symbol, weight in current_weights.items():
            print(f"{symbol}: {weight:.1%}")

# Example usage combining all steps
if __name__ == "__main__":
    print("=== Testing Complete Portfolio Construction ===")
    
    # Initialize all components
    data_pipeline = TradingDataPipeline()
    signal_generator = MomentumSignalGenerator()
    portfolio_constructor = PortfolioConstructor(max_positions=4, min_signal_threshold=0.5)
    
    # Step 1: Get data
    test_symbols = ['SPY', 'QQQ', 'IWM', 'EFA', 'TLT', 'GLD', 'VNQ', 'XLF']
    raw_data, returns_data, close_prices, quality_report = data_pipeline.get_market_data(
        symbols=test_symbols, 
        period='3y'
    )
    
    if raw_data is not None:
        # Step 2: Generate signals
        composite_signals, signal_components = signal_generator.generate_composite_signals(
            returns_data, close_prices
        )
        
        # Step 3: Construct portfolio
        portfolio_weights, rebalance_dates = portfolio_constructor.generate_portfolio_history(
            composite_signals, returns_data, close_prices
        )
        
        # Calculate portfolio performance
        metrics, portfolio_returns, cumulative_returns = portfolio_constructor.calculate_portfolio_metrics(
            portfolio_weights, returns_data, close_prices
        )
        
        # Print comprehensive summary
        portfolio_constructor.print_portfolio_summary(metrics, portfolio_weights)
        
        # Additional analysis
        print(f"\n=== REBALANCING ANALYSIS ===")
        print(f"Total rebalances: {len(rebalance_dates)}")
        print(f"Rebalancing frequency: ~{252/len(rebalance_dates):.0f} days")
        
        # Show recent portfolio evolution
        print(f"\n=== RECENT PORTFOLIO EVOLUTION ===")
        recent_weights = portfolio_weights.tail(10)
        non_zero_cols = recent_weights.columns[(recent_weights > 0.01).any()]
        print(recent_weights[non_zero_cols].round(3))
        
    else:
        print("Portfolio construction failed - no valid data")