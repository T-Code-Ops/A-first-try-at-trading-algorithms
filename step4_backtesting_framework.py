import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class TradingBacktester:
    """
    Comprehensive backtesting framework with transaction costs and risk analysis
    """
    
    def __init__(self, initial_capital=100000, transaction_cost=0.001, 
                 commission_per_trade=1.0, slippage=0.0005):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost    # 0.1% bid-ask spread
        self.commission_per_trade = commission_per_trade  # $1 per trade
        self.slippage = slippage                   # 0.05% market impact
        self.total_cost_per_trade = transaction_cost + slippage
        
    def calculate_transaction_costs(self, portfolio_weights):
        """
        Calculate realistic transaction costs based on portfolio changes
        
        Parameters:
        portfolio_weights (DataFrame): Portfolio weights over time
        
        Returns:
        Series: Daily transaction costs as percentage of portfolio value
        """
        print("Calculating transaction costs...")
        
        # Calculate portfolio turnover
        weight_changes = portfolio_weights.diff().abs()
        daily_turnover = weight_changes.sum(axis=1) / 2  # Divide by 2 to avoid double counting
        
        # Calculate costs
        transaction_costs = daily_turnover * self.total_cost_per_trade
        
        # Add fixed commission costs (estimate based on number of trades)
        trades_per_day = (weight_changes > 0.001).sum(axis=1)  # Count meaningful position changes
        commission_costs = trades_per_day * self.commission_per_trade / self.initial_capital
        
        total_costs = transaction_costs + commission_costs
        
        print(f"Average daily turnover: {daily_turnover.mean():.3%}")
        print(f"Average daily transaction cost: {total_costs.mean():.4%}")
        print(f"Annualized transaction cost: {total_costs.mean() * 252:.2%}")
        
        return total_costs
    
    def run_backtest(self, portfolio_weights, returns_data, close_prices):
        """
        Run complete backtest with transaction costs
        
        Parameters:
        portfolio_weights (DataFrame): Portfolio allocation history
        returns_data (dict): Return data from pipeline
        close_prices (DataFrame): Price data
        
        Returns:
        dict: Comprehensive backtest results
        """
        print("\n=== Running Backtest with Transaction Costs ===")
        
        daily_returns = returns_data['daily_returns']
        
        # Align data
        common_dates = portfolio_weights.index.intersection(daily_returns.index)
        portfolio_weights = portfolio_weights.loc[common_dates]
        daily_returns = daily_returns.loc[common_dates]
        
        # Calculate transaction costs
        transaction_costs = self.calculate_transaction_costs(portfolio_weights)
        
        # Calculate gross portfolio returns (before costs)
        gross_returns = pd.Series(index=common_dates, dtype=float)
        
        for date in common_dates:
            weights = portfolio_weights.loc[date].drop('CASH', errors='ignore')
            returns = daily_returns.loc[date].reindex(weights.index, fill_value=0)
            gross_returns.loc[date] = (weights * returns).sum()
        
        # Calculate net returns (after transaction costs)
        net_returns = gross_returns - transaction_costs.reindex(gross_returns.index, fill_value=0)
        
        # Calculate cumulative performance
        gross_cumulative = (1 + gross_returns).cumprod()
        net_cumulative = (1 + net_returns).cumprod()
        
        # Calculate comprehensive metrics
        metrics = self._calculate_comprehensive_metrics(
            gross_returns, net_returns, gross_cumulative, net_cumulative,
            daily_returns, transaction_costs
        )
        
        return {
            'gross_returns': gross_returns,
            'net_returns': net_returns,
            'gross_cumulative': gross_cumulative,
            'net_cumulative': net_cumulative,
            'transaction_costs': transaction_costs,
            'metrics': metrics,
            'portfolio_weights': portfolio_weights
        }
    
    def _calculate_comprehensive_metrics(self, gross_returns, net_returns, 
                                       gross_cumulative, net_cumulative,
                                       benchmark_returns, transaction_costs):
        """
        Calculate comprehensive performance metrics
        """
        print("Calculating performance metrics...")
        
        metrics = {}
        
        # Basic performance metrics (Net Returns)
        metrics['net_total_return'] = net_cumulative.iloc[-1] - 1
        metrics['net_annualized_return'] = (net_cumulative.iloc[-1]) ** (252 / len(net_returns)) - 1
        metrics['net_volatility'] = net_returns.std() * np.sqrt(252)
        metrics['net_sharpe_ratio'] = metrics['net_annualized_return'] / metrics['net_volatility']
        
        # Gross performance metrics
        metrics['gross_total_return'] = gross_cumulative.iloc[-1] - 1
        metrics['gross_annualized_return'] = (gross_cumulative.iloc[-1]) ** (252 / len(gross_returns)) - 1
        metrics['gross_volatility'] = gross_returns.std() * np.sqrt(252)
        metrics['gross_sharpe_ratio'] = metrics['gross_annualized_return'] / metrics['gross_volatility']
        
        # Transaction cost impact
        metrics['total_transaction_costs'] = transaction_costs.sum()
        metrics['annual_transaction_costs'] = transaction_costs.mean() * 252
        metrics['cost_drag'] = metrics['gross_annualized_return'] - metrics['net_annualized_return']
        
        # Risk metrics
        net_drawdown = self._calculate_drawdown(net_cumulative)
        metrics['max_drawdown'] = net_drawdown.min()
        metrics['calmar_ratio'] = metrics['net_annualized_return'] / abs(metrics['max_drawdown'])
        
        # Additional risk metrics
        metrics['win_rate'] = (net_returns > 0).mean()
        metrics['avg_win'] = net_returns[net_returns > 0].mean()
        metrics['avg_loss'] = net_returns[net_returns < 0].mean()
        metrics['profit_factor'] = abs(metrics['avg_win'] / metrics['avg_loss']) if metrics['avg_loss'] < 0 else np.inf
        
        # Downside metrics
        downside_returns = net_returns[net_returns < 0]
        metrics['downside_volatility'] = downside_returns.std() * np.sqrt(252)
        metrics['sortino_ratio'] = metrics['net_annualized_return'] / metrics['downside_volatility']
        
        # Benchmark comparison (SPY)
        if 'SPY' in benchmark_returns.columns:
            spy_returns = benchmark_returns['SPY'].loc[net_returns.index]
            spy_cumulative = (1 + spy_returns).cumprod()
            spy_annual = (spy_cumulative.iloc[-1]) ** (252 / len(spy_returns)) - 1
            spy_vol = spy_returns.std() * np.sqrt(252)
            
            metrics['benchmark_return'] = spy_annual
            metrics['benchmark_volatility'] = spy_vol
            metrics['excess_return'] = metrics['net_annualized_return'] - spy_annual
            metrics['tracking_error'] = (net_returns - spy_returns).std() * np.sqrt(252)
            metrics['information_ratio'] = metrics['excess_return'] / metrics['tracking_error']
            
            # Beta calculation
            beta = np.cov(net_returns, spy_returns)[0,1] / np.var(spy_returns)
            metrics['beta'] = beta
            metrics['alpha'] = metrics['net_annualized_return'] - spy_annual * beta
        
        return metrics
    
    def _calculate_drawdown(self, cumulative_returns):
        """Calculate drawdown series"""
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        return drawdown
    
    def monte_carlo_analysis(self, backtest_results, num_simulations=1000, confidence_levels=[0.05, 0.95]):
        """
        Monte Carlo analysis for strategy robustness
        
        Parameters:
        backtest_results (dict): Results from run_backtest
        num_simulations (int): Number of Monte Carlo simulations
        confidence_levels (list): Confidence levels for analysis
        
        Returns:
        dict: Monte Carlo analysis results
        """
        print(f"\nRunning Monte Carlo analysis ({num_simulations} simulations)...")
        
        net_returns = backtest_results['net_returns']
        
        # Bootstrap sampling of returns
        simulated_results = []
        
        for i in range(num_simulations):
            # Randomly sample returns with replacement
            sampled_returns = np.random.choice(net_returns.dropna(), size=len(net_returns), replace=True)
            
            # Calculate metrics for this simulation
            total_return = (1 + pd.Series(sampled_returns)).prod() - 1
            annualized_return = (1 + total_return) ** (252 / len(sampled_returns)) - 1
            volatility = pd.Series(sampled_returns).std() * np.sqrt(252)
            sharpe = annualized_return / volatility if volatility > 0 else 0
            
            # Calculate max drawdown for simulation
            cum_returns = (1 + pd.Series(sampled_returns)).cumprod()
            drawdown = self._calculate_drawdown(cum_returns)
            max_dd = drawdown.min()
            
            simulated_results.append({
                'annual_return': annualized_return,
                'volatility': volatility,
                'sharpe_ratio': sharpe,
                'max_drawdown': max_dd
            })
        
        # Convert to DataFrame for analysis
        mc_results = pd.DataFrame(simulated_results)
        
        # Calculate confidence intervals
        mc_analysis = {}
        for metric in mc_results.columns:
            mc_analysis[f'{metric}_mean'] = mc_results[metric].mean()
            mc_analysis[f'{metric}_std'] = mc_results[metric].std()
            for conf_level in confidence_levels:
                mc_analysis[f'{metric}_p{int(conf_level*100)}'] = mc_results[metric].quantile(conf_level)
        
        # Probability of outperforming benchmark
        if 'benchmark_return' in backtest_results['metrics']:
            benchmark_return = backtest_results['metrics']['benchmark_return']
            outperform_prob = (mc_results['annual_return'] > benchmark_return).mean()
            mc_analysis['prob_outperform_benchmark'] = outperform_prob
        
        print(f"Monte Carlo Analysis Complete:")
        print(f"  Expected Annual Return: {mc_analysis['annual_return_mean']:.2%} ± {mc_analysis['annual_return_std']:.2%}")
        print(f"  Expected Sharpe Ratio: {mc_analysis['sharpe_ratio_mean']:.3f} ± {mc_analysis['sharpe_ratio_std']:.3f}")
        print(f"  5th-95th percentile returns: {mc_analysis['annual_return_p5']:.2%} to {mc_analysis['annual_return_p95']:.2%}")
        
        return mc_analysis, mc_results
    
    def performance_attribution(self, backtest_results, signal_components):
        """
        Analyze which signal factors contributed most to performance
        
        Parameters:
        backtest_results (dict): Backtest results
        signal_components (Panel): Individual signal factors
        
        Returns:
        DataFrame: Performance attribution analysis
        """
        print("\nPerforming signal attribution analysis...")
        
        portfolio_returns = backtest_results['net_returns']
        portfolio_weights = backtest_results['portfolio_weights']
        
        # Calculate correlation between returns and each signal factor
        attribution = {}
        
        # Get dates where we have both returns and signals
        common_dates = portfolio_returns.index.intersection(
            signal_components['composite_signal'].index
        )
        
        if len(common_dates) < 50:
            print("Insufficient data for attribution analysis")
            return pd.DataFrame()
        
        portfolio_returns_aligned = portfolio_returns.loc[common_dates]
        
        # Analyze correlation with each signal component
        for signal_name in ['price_momentum', 'risk_adjusted_momentum', 
                           'relative_strength', 'trend_consistency']:
            
            if signal_name in signal_components:
                signal_data = signal_components[signal_name].loc[common_dates]
                
                # Calculate weighted average signal strength
                weights_aligned = portfolio_weights.loc[common_dates].drop('CASH', axis=1, errors='ignore')
                
                weighted_signals = []
                for date in common_dates:
                    weights = weights_aligned.loc[date]
                    signals = signal_data.loc[date]
                    
                    # Calculate portfolio-weighted average signal
                    common_symbols = weights.index.intersection(signals.index)
                    if len(common_symbols) > 0:
                        w = weights.loc[common_symbols]
                        s = signals.loc[common_symbols]
                        weighted_avg = (w * s).sum() / w.sum() if w.sum() > 0 else np.nan
                        weighted_signals.append(weighted_avg)
                    else:
                        weighted_signals.append(np.nan)
                
                weighted_signal_series = pd.Series(weighted_signals, index=common_dates)
                
                # Calculate correlation with returns
                correlation = portfolio_returns_aligned.corr(weighted_signal_series)
                attribution[signal_name] = {
                    'correlation_with_returns': correlation,
                    'avg_signal_strength': weighted_signal_series.mean(),
                    'signal_volatility': weighted_signal_series.std()
                }
        
        attribution_df = pd.DataFrame(attribution).T
        
        print("Signal Attribution Analysis:")
        print(attribution_df.round(4))
        
        return attribution_df
    
    def rolling_performance_analysis(self, backtest_results, window_months=12):
        """
        Analyze performance over rolling windows to check consistency
        
        Parameters:
        backtest_results (dict): Backtest results
        window_months (int): Rolling window size in months
        
        Returns:
        DataFrame: Rolling performance metrics
        """
        print(f"\nAnalyzing rolling {window_months}-month performance...")
        
        net_returns = backtest_results['net_returns']
        window_days = window_months * 21  # Approximate trading days per month
        
        if len(net_returns) < window_days:
            print(f"Insufficient data for {window_months}-month rolling analysis")
            return pd.DataFrame()
        
        rolling_metrics = pd.DataFrame(index=net_returns.index)
        
        # Calculate rolling metrics
        rolling_metrics['rolling_return'] = net_returns.rolling(window_days).apply(
            lambda x: (1 + x).prod() - 1
        )
        rolling_metrics['rolling_volatility'] = net_returns.rolling(window_days).std() * np.sqrt(252)
        rolling_metrics['rolling_sharpe'] = (rolling_metrics['rolling_return'] * 252/window_days) / rolling_metrics['rolling_volatility']
        
        # Rolling max drawdown
        cumulative = (1 + net_returns).cumprod()
        rolling_metrics['rolling_max_dd'] = cumulative.rolling(window_days).apply(
            lambda x: ((x - x.expanding().max()) / x.expanding().max()).min()
        )
        
        # Performance consistency metrics
        valid_rolling = rolling_metrics.dropna()
        consistency_metrics = {
            'positive_periods_pct': (valid_rolling['rolling_return'] > 0).mean(),
            'avg_rolling_return': valid_rolling['rolling_return'].mean(),
            'return_volatility': valid_rolling['rolling_return'].std(),
            'avg_rolling_sharpe': valid_rolling['rolling_sharpe'].mean(),
            'min_rolling_sharpe': valid_rolling['rolling_sharpe'].min(),
            'max_rolling_sharpe': valid_rolling['rolling_sharpe'].max()
        }
        
        print(f"Rolling Performance Consistency ({window_months}-month windows):")
        for metric, value in consistency_metrics.items():
            if 'pct' in metric:
                print(f"  {metric}: {value:.1%}")
            else:
                print(f"  {metric}: {value:.3f}")
        
        return rolling_metrics, consistency_metrics
    
    def generate_performance_report(self, backtest_results, signal_components=None):
        """
        Generate comprehensive performance report
        
        Parameters:
        backtest_results (dict): Complete backtest results
        signal_components (Panel): Signal factor data for attribution
        
        Returns:
        dict: Complete performance analysis
        """
        print(f"\n{'='*60}")
        print(f"COMPREHENSIVE BACKTESTING REPORT")
        print(f"{'='*60}")
        
        metrics = backtest_results['metrics']
        
        # Core Performance
        print(f"\nCORE PERFORMANCE METRICS:")
        print(f"Initial Capital:        ${self.initial_capital:,.0f}")
        print(f"Final Value (Net):      ${self.initial_capital * (1 + metrics['net_total_return']):,.0f}")
        print(f"Total Return (Net):     {metrics['net_total_return']:.2%}")
        print(f"Total Return (Gross):   {metrics['gross_total_return']:.2%}")
        print(f"Annualized Return:      {metrics['net_annualized_return']:.2%}")
        print(f"Annualized Volatility:  {metrics['net_volatility']:.2%}")
        print(f"Sharpe Ratio:           {metrics['net_sharpe_ratio']:.3f}")
        
        # Risk Metrics
        print(f"\nRISK METRICS:")
        print(f"Maximum Drawdown:       {metrics['max_drawdown']:.2%}")
        print(f"Calmar Ratio:           {metrics['calmar_ratio']:.3f}")
        print(f"Sortino Ratio:          {metrics['sortino_ratio']:.3f}")
        print(f"Win Rate:               {metrics['win_rate']:.1%}")
        print(f"Profit Factor:          {metrics['profit_factor']:.2f}")
        
        # Transaction Cost Analysis
        print(f"\nTRANSACTION COST ANALYSIS:")
        print(f"Total Cost Drag:        {metrics['cost_drag']:.2%}")
        print(f"Annual Cost Drag:       {metrics['annual_transaction_costs']:.2%}")
        print(f"Cost as % of Returns:   {(metrics['cost_drag'] / metrics['gross_annualized_return'] * 100):.1f}%")
        
        # Benchmark Comparison
        if 'benchmark_return' in metrics:
            print(f"\nBENCHMARK COMPARISON (SPY):")
            print(f"Benchmark Return:       {metrics['benchmark_return']:.2%}")
            print(f"Excess Return:          {metrics['excess_return']:.2%}")
            print(f"Information Ratio:      {metrics['information_ratio']:.3f}")
            print(f"Beta:                   {metrics['beta']:.2f}")
            print(f"Alpha:                  {metrics['alpha']:.2%}")
        
        # Run additional analyses
        analysis_results = {
            'core_metrics': metrics,
            'backtest_results': backtest_results
        }
        
        # Monte Carlo analysis
        try:
            mc_analysis, mc_results = self.monte_carlo_analysis(backtest_results)
            analysis_results['monte_carlo'] = mc_analysis
            print(f"\nMONTE CARLO ANALYSIS:")
            print(f"Expected Return:        {mc_analysis['annual_return_mean']:.2%} ± {mc_analysis['annual_return_std']:.2%}")
            print(f"5%-95% Return Range:    {mc_analysis['annual_return_p5']:.2%} to {mc_analysis['annual_return_p95']:.2%}")
            if 'prob_outperform_benchmark' in mc_analysis:
                print(f"Prob. Outperform SPY:   {mc_analysis['prob_outperform_benchmark']:.1%}")
        except Exception as e:
            print(f"Monte Carlo analysis failed: {str(e)}")
        
        # Rolling performance analysis
        try:
            rolling_perf, consistency = self.rolling_performance_analysis(backtest_results)
            analysis_results['rolling_performance'] = consistency
            print(f"\nROLLING PERFORMANCE (12-month windows):")
            print(f"Positive Periods:       {consistency['positive_periods_pct']:.1%}")
            print(f"Average Rolling Return: {consistency['avg_rolling_return']:.2%}")
            print(f"Sharpe Range:           {consistency['min_rolling_sharpe']:.2f} to {consistency['max_rolling_sharpe']:.2f}")
        except Exception as e:
            print(f"Rolling analysis failed: {str(e)}")
        
        # Signal attribution analysis
        if signal_components is not None:
            try:
                attribution = self.performance_attribution(backtest_results, signal_components)
                analysis_results['signal_attribution'] = attribution
                print(f"\nSIGNAL ATTRIBUTION:")
                for signal, data in attribution.iterrows():
                    print(f"{signal}: correlation = {data['correlation_with_returns']:.3f}")
            except Exception as e:
                print(f"Attribution analysis failed: {str(e)}")
        
        print(f"\n{'='*60}")
        
        return analysis_results
    
    def plot_performance_charts(self, backtest_results):
        """
        Generate performance visualization charts
        
        Parameters:
        backtest_results (dict): Backtest results
        """
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Chart 1: Cumulative Performance
            axes[0,0].plot(backtest_results['net_cumulative'].index, 
                          backtest_results['net_cumulative'].values, 
                          label='Strategy (Net)', linewidth=2)
            axes[0,0].plot(backtest_results['gross_cumulative'].index, 
                          backtest_results['gross_cumulative'].values, 
                          label='Strategy (Gross)', linewidth=1, alpha=0.7)
            axes[0,0].set_title('Cumulative Returns')
            axes[0,0].legend()
            axes[0,0].grid(True, alpha=0.3)
            
            # Chart 2: Drawdown
            net_cumulative = backtest_results['net_cumulative']
            drawdown = self._calculate_drawdown(net_cumulative)
            axes[0,1].fill_between(drawdown.index, drawdown.values, 0, alpha=0.3, color='red')
            axes[0,1].plot(drawdown.index, drawdown.values, color='red', linewidth=1)
            axes[0,1].set_title('Drawdown')
            axes[0,1].grid(True, alpha=0.3)
            
            # Chart 3: Rolling Returns
            net_returns = backtest_results['net_returns']
            rolling_6m = net_returns.rolling(126).apply(lambda x: (1 + x).prod() - 1)
            axes[1,0].plot(rolling_6m.index, rolling_6m.values)
            axes[1,0].set_title('Rolling 6-Month Returns')
            axes[1,0].grid(True, alpha=0.3)
            
            # Chart 4: Transaction Costs
            transaction_costs = backtest_results['transaction_costs']
            cumulative_costs = transaction_costs.cumsum()
            axes[1,1].plot(cumulative_costs.index, cumulative_costs.values)
            axes[1,1].set_title('Cumulative Transaction Costs')
            axes[1,1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print("Performance charts generated successfully")
            
        except Exception as e:
            print(f"Chart generation failed: {str(e)}")

# Example usage - Complete integrated backtest
if __name__ == "__main__":
    print("=== Running Complete Integrated Backtest ===")
    
    # Initialize all components
    data_pipeline = TradingDataPipeline()
    signal_generator = MomentumSignalGenerator()
    portfolio_constructor = PortfolioConstructor(max_positions=4)
    backtester = TradingBacktester(initial_capital=100000)
    
    # Full pipeline test
    symbols = ['SPY', 'QQQ', 'IWM', 'EFA', 'EEM', 'TLT', 'GLD', 'VNQ']
    
    # Step 1: Data
    raw_data, returns_data, close_prices, quality_report = data_pipeline.get_market_data(
        symbols=symbols, period='3y'
    )
    
    if raw_data is not None:
        # Step 2: Signals
        composite_signals, signal_components = signal_generator.generate_composite_signals(
            returns_data, close_prices
        )
        
        # Step 3: Portfolio
        portfolio_weights, rebalance_dates = portfolio_constructor.generate_portfolio_history(
            composite_signals, returns_data, close_prices
        )
        
        # Step 4: Backtest
        backtest_results = backtester.run_backtest(
            portfolio_weights, returns_data, close_prices
        )
        
        # Generate comprehensive report
        full_analysis = backtester.generate_performance_report(
            backtest_results, signal_components
        )
        
        print(f"\n=== BACKTEST COMPLETE ===")
        print(f"Strategy successfully tested over {len(backtest_results['net_returns'])} trading days")
        
    else:
        print("Backtest failed - no valid data")