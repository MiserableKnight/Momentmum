"""
数据获取模块
负责从akshare获取ETF历史数据

直接运行此文件下载数据:
    python data_fetcher.py
"""
import sys

# 检查是否在虚拟环境中
if sys.prefix == sys.base_prefix:
    print("错误：未检测到虚拟环境！")
    print("请先激活虚拟环境:")
    print("  Windows: .venv\\Scripts\\activate")
    print("  Linux/Mac: source .venv/bin/activate")
    sys.exit(1)

import akshare as ak
import pandas as pd
from datetime import datetime
from utils import load_config, save_data


def get_etf_data(symbol, start_date, end_date, period='daily', adjust='qfq'):
    """
    获取ETF基金历史数据

    参数:
        symbol: str, ETF代码
        start_date: str, 开始日期，格式：YYYYMMDD
        end_date: str, 结束日期，格式：YYYYMMDD
        period: str, 周期，daily/weekly/monthly
        adjust: str, 复权方式，qfq(前复权)/hfq(后复权)/""(不复权)

    返回:
        DataFrame: ETF历史数据
    """
    try:
        df = ak.fund_etf_hist_em(
            symbol=symbol,
            period=period,
            start_date=start_date,
            end_date=end_date,
            adjust=adjust
        )
        return df
    except Exception as e:
        print(f"获取ETF {symbol} 数据失败: {e}")
        return None


def fetch_multiple_etfs(symbols, start_date, end_date, period='daily', adjust='qfq'):
    """
    批量获取多个ETF的数据

    参数:
        symbols: list, ETF代码列表
        start_date: str, 开始日期
        end_date: str, 结束日期
        period: str, 周期
        adjust: str, 复权方式

    返回:
        dict: {symbol: DataFrame}
    """
    all_data = {}
    for symbol in symbols:
        print(f"正在获取ETF {symbol} 的数据...")
        df = get_etf_data(symbol, start_date, end_date, period, adjust)
        if df is not None and not df.empty:
            all_data[symbol] = df
            print(f"  成功获取 {len(df)} 条数据")
        else:
            print(f"  ETF {symbol} 数据获取失败或为空")
    return all_data


def print_data_summary(df, symbol):
    """
    打印数据摘要信息

    参数:
        df: DataFrame, ETF历史数据
        symbol: str, ETF代码
    """
    if df is None or df.empty:
        print("没有数据可显示")
        return

    print(f"\n{'='*60}")
    print(f"ETF {symbol} 数据摘要")
    print(f"{'='*60}")
    print(f"\n最新交易日数据:")
    print(df.tail(1).to_string())

    print(f"\n统计信息:")
    print(f"  最高价: {df['最高'].max():.2f}")
    print(f"  最低价: {df['最低'].min():.2f}")
    print(f"  平均价: {df['收盘'].mean():.2f}")
    print(f"  价格波动: {df['最高'].max() - df['最低'].min():.2f}")

    if len(df) > 1:
        change = ((df['收盘'].iloc[-1] - df['收盘'].iloc[0]) / df['收盘'].iloc[0] * 100)
        print(f"  期间涨跌幅: {change:.2f}%")

    print(f"\n{'='*60}\n")


def main():
    """数据下载主程序"""
    config = load_config('./data_config.yaml')
    if config is None:
        print("配置文件加载失败，程序退出")
        return

    fetch = config['fetch']
    storage = config['storage']
    output = config['output']
    symbols = config['symbols']

    # 处理结束日期
    end_date = fetch['end_date'] if fetch['end_date'] else datetime.now().strftime('%Y%m%d')

    print(f"{'='*80}")
    print(f"ETF数据下载")
    print(f"{'='*80}")
    print(f"配置信息:")
    print(f"  标的数量: {len(symbols)}")
    print(f"  标的列表: {', '.join(symbols)}")
    print(f"  日期范围: {fetch['start_date']} ~ {end_date}")
    print(f"  复权方式: {fetch['adjust'] if fetch['adjust'] else '不复权'}")
    print(f"  周期: {fetch['period']}")
    print(f"  保存格式: {storage['format']}")
    print(f"{'='*80}\n")

    # 获取数据
    print(f"开始获取ETF数据...")
    all_data = fetch_multiple_etfs(
        symbols=symbols,
        start_date=fetch['start_date'],
        end_date=end_date,
        period=fetch['period'],
        adjust=fetch['adjust']
    )

    if not all_data:
        print("\n错误：未能获取任何ETF数据，程序退出")
        return

    # 打印数据摘要
    if output['print_summary']:
        print(f"\n数据摘要:")
        for symbol, df in all_data.items():
            print_data_summary(df, symbol)

    # 保存数据
    print(f"\n保存ETF数据...")
    for symbol, df in all_data.items():
        save_data(df, symbol, storage['data_path'],
                  fetch['start_date'], end_date,
                  file_format=storage['format'])

    print(f"\n{'='*80}")
    print(f"数据下载完成！共处理 {len(all_data)}/{len(symbols)} 个标的")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()

