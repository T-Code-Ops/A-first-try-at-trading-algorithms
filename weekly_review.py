from main_trading_system import AlgorithmicTradingSystem
import pandas as pd
from datetime import datetime, timedelta

def weekly_performance_review():
    """Generate weekly performance summary"""
    
    system = AlgorithmicTradingSystem()
    
    # Run updated backtest
    results = system.run_complete_backtest(period='1y')
    
    if results:
        metrics = results['final_analysis']['core_metrics']
        
        print(f"\n=== WEEKLY PERFORMANCE REVIEW ===")
        print(f"Date: {datetime.now().strftime('%Y-%m-%d')}")
        print(f"YTD Return: {metrics['net_annualized_return']:.2%}")
        print(f"Sharpe Ratio: {metrics['net_sharpe_ratio']:.3f}")
        print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
        
        # Save weekly report
        timestamp = datetime.now().strftime('%Y%m%d')
        
        summary = pd.DataFrame([{
            'date': datetime.now(),
            'annual_return': metrics['net_annualized_return'],
            'sharpe_ratio': metrics['net_sharpe_ratio'],
            'max_drawdown': metrics['max_drawdown'],
            'volatility': metrics['net_volatility']
        }])
        
        summary.to_csv(f'results/weekly_review_{timestamp}.csv', index=False)
        print(f"Weekly review saved to results/weekly_review_{timestamp}.csv")

if __name__ == "__main__":
    weekly_performance_review()