"""
动量策略回测系统 - 主程序入口
执行策略回测并可视化结果
"""
import sys

# 检查是否在虚拟环境中
if sys.prefix == sys.base_prefix:
    print("错误：未检测到虚拟环境！")
    print("请先激活虚拟环境:")
    print("  Windows: .venv\\Scripts\\activate")
    print("  Linux/Mac: source .venv/bin/activate")
    sys.exit(1)

from strategy import momentum_backtest
from visualizer import visualize_backtest_results
from utils import load_config, load_data, save_backtest_results


def main():
    """回测主程序"""
    config = load_config('./strategy_config.yaml')
    if config is None:
        print("配置文件加载失败，程序退出")
        return

    strategy = config['strategy']
    benchmark = config['benchmark']
    portfolio_config = config['portfolio']
    backtest_window = config['backtest_window']
    data_source = config['data_source']
    output = config['output']
    plot = config['plot']

    # 处理symbols配置（支持两种格式：字符串列表或字典列表）
    symbols_list = portfolio_config['symbols']
    if isinstance(symbols_list[0], dict):
        # 字典格式：[{code: xxx, name: xxx}, ...]
        symbols = [item['code'] for item in symbols_list]
        symbol_names = {item['code']: item['name'] for item in symbols_list}
    else:
        # 字符串格式：[xxx, xxx, ...]
        symbols = symbols_list
        symbol_names = {}

    # 加载data_config获取数据文件的日期范围（文件名）
    data_config = load_config('./data_config.yaml')
    if data_config is None:
        print("数据配置文件加载失败，程序退出")
        return

    print(f"{'='*80}")
    print(f"动量策略回测")
    print(f"{'='*80}")
    print(f"配置信息:")
    print(f"  投资组合: {', '.join(symbol_names.get(s, s) for s in symbols)}")
    print(f"  回测窗口: {backtest_window['start_date']} ~ {backtest_window['end_date']}")
    print(f"  动量周期: {strategy['momentum_period']}天")
    ma_window = strategy.get('ma_window', 0)
    print(f"  均线过滤: {'MA' + str(ma_window) if ma_window > 0 else '关闭'}")
    print(f"  持有数量: {strategy['top_n']}个")
    print(f"  调仓频率: {strategy['rebalance_frequency']}天")
    print(f"  初始资金: {strategy['initial_capital']}")
    print(f"{'='*80}\n")

    # 加载数据
    print(f"从本地加载数据...")
    all_data = {}

    # 收集所有需要加载的标的（投资组合 + 债券 + 基准）
    all_symbols_to_load = list(symbols)

    # 添加债券标的（如果配置了且不在投资组合中）
    if strategy.get('risk_control', {}).get('enabled', False):
        bond_symbol = strategy['risk_control'].get('bond_symbol')
        if bond_symbol and bond_symbol not in all_symbols_to_load:
            all_symbols_to_load.append(bond_symbol)

    # 添加基准标的（如果不在投资组合中）
    # 注意：Benchmark 仅用于业绩评价对比，不参与策略信号
    benchmark_symbol = benchmark.get('symbol', '510300')
    if benchmark_symbol not in all_symbols_to_load:
        all_symbols_to_load.append(benchmark_symbol)

    # 加载所有需要的数据
    for symbol in all_symbols_to_load:
        # 使用data_config的日期范围作为文件名，用backtest_window过滤数据
        df = load_data(
            symbol=symbol,
            data_path=data_source['data_path'],
            file_start_date=data_config['fetch']['start_date'],
            file_end_date=data_config['fetch']['end_date'],
            file_format=data_source['format'],
            backtest_start_date=backtest_window['start_date'],
            backtest_end_date=backtest_window['end_date']
        )
        if df is not None and not df.empty:
            all_data[symbol] = df
            # 显示加载信息（区分是否在投资组合中）
            if symbol in symbols:
                print(f"  {symbol_names.get(symbol, symbol)}: 加载 {len(df)} 条数据")
            elif symbol == bond_symbol:
                print(f"  备选债券 {symbol}: 加载 {len(df)} 条数据")
            elif symbol == benchmark_symbol:
                print(f"  基准标的 {symbol}: 加载 {len(df)} 条数据")
        else:
            print(f"  {symbol}: 数据加载失败或为空")

    if not all_data:
        print("错误：未能加载任何数据，请先运行 python data_fetcher.py 下载数据")
        return

    print(f"\n开始执行动量策略回测...")

    # 执行回测
    backtest_results = momentum_backtest(all_data, strategy, benchmark, symbol_names)

    if backtest_results:
        # 保存或显示结果
        if output['save_results']:
            results_path = output['results_path']
            plot_format = plot['format']
            save_backtest_results(backtest_results, results_path, plot_format)
        else:
            visualize_backtest_results(backtest_results)
    else:
        print("回测失败")


if __name__ == "__main__":
    main()
