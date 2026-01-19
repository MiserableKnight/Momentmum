"""
工具函数模块
提供配置加载、目录创建、文件保存等通用功能
"""
import yaml
import pandas as pd
from pathlib import Path


def load_config(config_path):
    """
    加载配置文件

    参数:
        config_path: str, 配置文件路径

    返回:
        dict: 配置字典
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        print(f"加载配置文件失败: {e}")
        return None


def create_directory(path):
    """
    创建目录（如果不存在）

    参数:
        path: str, 目录路径
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def save_data(df, symbol, data_path, start_date, end_date, file_format='parquet'):
    """
    保存数据到文件（支持Parquet和CSV）

    参数:
        df: DataFrame, 数据
        symbol: str, ETF代码
        data_path: str, 保存路径
        start_date: str, 开始日期
        end_date: str, 结束日期
        file_format: str, 文件格式 (parquet/csv)
    """
    try:
        create_directory(data_path)
        base_name = f"etf_{symbol}_{start_date}-{end_date}"

        if file_format == 'parquet':
            filename = f"{data_path}{base_name}.parquet"
            df.to_parquet(filename, index=False, engine='pyarrow')
            file_size = Path(filename).stat().st_size / 1024  # KB
            print(f"  数据已保存至: {filename} ({file_size:.1f} KB)")
        else:  # csv
            filename = f"{data_path}{base_name}.csv"
            df.to_csv(filename, index=False, encoding='utf-8-sig')
            print(f"  数据已保存至: {filename}")
    except Exception as e:
        print(f"  保存数据失败: {e}")


def save_data_to_csv(df, symbol, data_path, start_date, end_date):
    """
    保存数据到CSV文件（便捷函数）

    参数:
        df: DataFrame, 数据
        symbol: str, ETF代码
        data_path: str, 保存路径
        start_date: str, 开始日期
        end_date: str, 结束日期
    """
    save_data(df, symbol, data_path, start_date, end_date, file_format='csv')


def load_data(symbol, data_path, file_start_date, file_end_date, file_format='parquet', backtest_start_date=None, backtest_end_date=None):
    """
    从文件加载数据，并根据回测窗口过滤

    参数:
        symbol: str, ETF代码或指数代码（支持 "index_000985" 格式）
        data_path: str, 数据路径
        file_start_date: str, 数据文件的开始日期（用于构建文件名）
        file_end_date: str, 数据文件的结束日期（用于构建文件名）
        file_format: str, 文件格式 (parquet/csv)
        backtest_start_date: str, 回测窗口开始日期（可选，用于过滤数据）
        backtest_end_date: str, 回测窗口结束日期（可选，用于过滤数据）

    返回:
        DataFrame: 数据（已根据回测窗口过滤）
    """
    try:
        # 判断是指数数据还是ETF数据
        if symbol.startswith('index_'):
            # 指数数据：文件名前缀为 "index_"，存放在 data/index/ 目录下
            base_name = f"{symbol}_{file_start_date}-{file_end_date}"
            filename = f"{data_path}index/{base_name}.{file_format}"
        else:
            # ETF数据：文件名前缀为 "etf_"，存放在 data/ 目录下
            base_name = f"etf_{symbol}_{file_start_date}-{file_end_date}"
            filename = f"{data_path}{base_name}.{file_format}"

        if file_format == 'parquet':
            df = pd.read_parquet(filename, engine='pyarrow')
        else:  # csv
            df = pd.read_csv(filename, encoding='utf-8-sig')

        # 根据回测窗口过滤数据
        if backtest_start_date and backtest_end_date:
            # 转换日期格式（从 YYYYMMDD 到 YYYY-MM-DD）
            start = pd.to_datetime(backtest_start_date, format='%Y%m%d')
            end = pd.to_datetime(backtest_end_date, format='%Y%m%d')

            # 假设数据中有一个日期列（需要根据实际数据结构调整）
            # 这里假设列名为 '日期' 或 'date'
            date_col = None
            for col in df.columns:
                if '日期' in col or 'date' in col.lower():
                    date_col = col
                    break

            if date_col:
                df[date_col] = pd.to_datetime(df[date_col])
                df = df[(df[date_col] >= start) & (df[date_col] <= end)]
                df = df.reset_index(drop=True)

        return df
    except Exception as e:
        print(f"  加载数据失败: {e}")
        return None


def save_backtest_results(results, results_path, plot_format='png'):
    """
    保存回测结果到文件

    参数:
        results: dict, 回测结果
        results_path: str, 保存路径
        plot_format: str, 图片格式
    """
    from visualizer import visualize_backtest_results

    create_directory(results_path)

    # 保存回测图表
    chart_path = f"{results_path}backtest_results.{plot_format}"
    visualize_backtest_results(results, save_path=chart_path)
