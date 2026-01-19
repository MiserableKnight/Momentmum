"""
可视化模块
负责策略结果的可视化展示
"""
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def visualize_backtest_results(results, save_path=None):
    """
    可视化回测结果

    参数:
        results: dict, 回测结果
        save_path: str, 保存路径
    """
    if results is None or not results['dates']:
        print("没有回测结果可显示")
        return

    dates = results['dates']
    portfolio_values = results['portfolio_value']
    benchmark_values = results['benchmark_value']
    metrics = results['metrics']
    positions = results['positions']

    # 计算初始资金
    initial_capital = portfolio_values[0] if portfolio_values else 100000

    fig, axes = plt.subplots(3, 1, figsize=(14, 12))

    # 1. 收益率曲线（累计收益率）
    portfolio_returns = [(v - initial_capital) / initial_capital * 100 for v in portfolio_values]
    benchmark_returns = [(v - initial_capital) / initial_capital * 100 for v in benchmark_values]

    # 获取基准名称
    benchmark_name = metrics.get('benchmark_name', '基准')

    axes[0].plot(dates, portfolio_returns, label='动量策略', linewidth=2, color='#2E86DE')
    axes[0].plot(dates, benchmark_returns, label=benchmark_name, linewidth=2, color='#EE5A6F', linestyle='--')
    axes[0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[0].set_title('收益率曲线', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('累计收益率 (%)', fontsize=12)
    axes[0].legend(loc='best')
    axes[0].grid(True, alpha=0.3)

    # 2. 回撤曲线
    portfolio_values_arr = np.array(portfolio_values)
    cummax = np.maximum.accumulate(portfolio_values_arr)
    drawdowns = (portfolio_values_arr - cummax) / cummax

    axes[1].fill_between(dates, drawdowns * 100, 0, color='#EE5A6F', alpha=0.3)
    axes[1].plot(dates, drawdowns * 100, color='#EE5A6F', linewidth=1.5)
    axes[1].set_title('回撤曲线', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('回撤 (%)', fontsize=12)
    axes[1].grid(True, alpha=0.3)

    # 3. 仓位曲线（持有的ETF数量）
    holdings_count = []
    for pos in positions:
        # 计算非零持仓的数量
        count = sum(1 for shares in pos.values() if shares > 0)
        holdings_count.append(count)

    axes[2].plot(dates, holdings_count, linewidth=2, color='#26DE81')
    axes[2].set_title('持仓数量', fontsize=14, fontweight='bold')
    axes[2].set_ylabel('持仓ETF数量', fontsize=12)
    axes[2].set_xlabel('日期', fontsize=12)
    axes[2].set_yticks(range(0, max(holdings_count) + 1))
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"回测图表已保存至: {save_path}")

    plt.show()

    # 打印性能指标
    print_performance_metrics(metrics)


def print_performance_metrics(metrics):
    """
    打印性能指标

    参数:
        metrics: dict, 性能指标
    """
    print(f"\n{'='*80}")
    print(f"策略回测结果")
    print(f"{'='*80}")

    print(f"\n收益率指标:")
    print(f"  策略总收益率:      {metrics['total_return']*100:.2f}%")
    print(f"  基准总收益率:      {metrics['benchmark_total_return']*100:.2f}%")
    print(f"  超额收益:          {(metrics['total_return']-metrics['benchmark_total_return'])*100:.2f}%")
    print(f"  策略年化收益率:    {metrics['annual_return']*100:.2f}%")
    print(f"  基准年化收益率:    {metrics['benchmark_annual_return']*100:.2f}%")

    print(f"\n风险指标:")
    print(f"  年化波动率:        {metrics['volatility']*100:.2f}%")
    print(f"  夏普比率:          {metrics['sharpe_ratio']:.2f}")
    print(f"  最大回撤:          {metrics['max_drawdown']*100:.2f}%")
    print(f"  基准最大回撤:      {metrics['benchmark_max_drawdown']*100:.2f}%")

    print(f"\n交易统计:")
    print(f"  胜率:              {metrics['win_rate']*100:.2f}%")
    print(f"  交易天数:          {metrics['n_days']}")
    print(f"  初始资金:          {metrics['final_value']/ (1+metrics['total_return']):.2f}")
    print(f"  最终资金:          {metrics['final_value']:.2f}")

    print(f"\n{'='*80}\n")
