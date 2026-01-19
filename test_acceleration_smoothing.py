"""
加速度平滑效果对比测试
直观展示原始加速度 vs EMA平滑后加速度的差异
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def calculate_raw_acceleration(prices, v_period, a_period):
    """
    计算原始加速度（未平滑）
    """
    # 计算速度
    v_series = prices.pct_change(v_period)
    # 计算加速度
    a_series = v_series.diff(a_period)
    return v_series, a_series


def calculate_smoothed_acceleration(prices, v_period, a_period, smooth_window):
    """
    计算平滑后的加速度（使用EMA）
    """
    # 先对价格平滑
    prices_smooth = prices.ewm(span=smooth_window, adjust=False).mean()
    # 计算速度
    v_series = prices_smooth.pct_change(v_period)
    # 计算加速度
    a_series = v_series.diff(a_period)
    return v_series, a_series


def plot_acceleration_comparison(df, symbol_name, v_period=20, a_period=10, smooth_window=5):
    """
    绘制原始加速度 vs 平滑加速度对比图

    参数:
        df: DataFrame, 包含'日期'和'收盘'列
        symbol_name: str, 标的名称（用于标题）
        v_period: int, 速度周期
        a_period: int, 加速度周期
        smooth_window: int, 平滑窗口
    """
    # 准备数据
    prices = df['收盘'].reset_index(drop=True)
    dates = pd.to_datetime(df['日期']).reset_index(drop=True)

    # 计算原始和平滑的加速度
    v_raw, a_raw = calculate_raw_acceleration(prices, v_period, a_period)
    v_smooth, a_smooth = calculate_smoothed_acceleration(prices, v_period, a_period, smooth_window)

    # 创建图表
    fig, axes = plt.subplots(4, 1, figsize=(14, 10))

    # 图1: 价格走势
    axes[0].plot(dates, prices, 'b-', linewidth=1, alpha=0.7)
    axes[0].set_ylabel('价格', fontsize=11)
    axes[0].set_title(f'{symbol_name} - 价格走势', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)

    # 图2: 速度对比
    axes[1].plot(dates, v_raw, 'b-', linewidth=0.5, alpha=0.5, label='原始速度')
    axes[1].plot(dates, v_smooth, 'r-', linewidth=1.5, label=f'平滑速度(EMA{smooth_window})')
    axes[1].axhline(y=0, color='k', linestyle='--', linewidth=0.8)
    axes[1].set_ylabel('速度', fontsize=11)
    axes[1].set_title('速度对比', fontsize=12)
    axes[1].legend(loc='upper left', fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # 图3: 加速度对比
    axes[2].plot(dates, a_raw, 'b-', linewidth=0.5, alpha=0.5, label='原始加速度')
    axes[2].plot(dates, a_smooth, 'r-', linewidth=1.5, label=f'平滑加速度(EMA{smooth_window})')
    axes[2].axhline(y=0, color='k', linestyle='--', linewidth=0.8)
    axes[2].set_ylabel('加速度', fontsize=11)
    axes[2].set_title('加速度对比', fontsize=12)
    axes[2].legend(loc='upper left', fontsize=9)
    axes[2].grid(True, alpha=0.3)

    # 图4: 噪音水平对比（使用滚动标准差）
    window = 20
    raw_std = a_raw.rolling(window=window).std()
    smooth_std = a_smooth.rolling(window=window).std()
    axes[3].plot(dates, raw_std, 'b-', linewidth=0.8, alpha=0.6, label='原始加速度波动率')
    axes[3].plot(dates, smooth_std, 'r-', linewidth=1.5, label=f'平滑后波动率(EMA{smooth_window})')
    axes[3].set_ylabel('波动率', fontsize=11)
    axes[3].set_xlabel('日期', fontsize=11)
    axes[3].set_title(f'噪音水平对比（{window}日滚动标准差）', fontsize=12)
    axes[3].legend(loc='upper left', fontsize=9)
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存图表
    output_dir = Path('./results')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'acceleration_comparison_{symbol_name.replace(" ", "_")}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"对比图已保存: {output_path}")

    # 计算并输出统计信息
    print(f"\n{'='*60}")
    print(f"{symbol_name} - 加速度平滑效果统计")
    print(f"{'='*60}")
    print(f"速度周期: {v_period}天 | 加速度周期: {a_period}天 | 平滑窗口: EMA{smooth_window}")
    print(f"{'='*60}")

    # 计算有效数据的标准差（作为噪音度量）
    valid_raw = a_raw.dropna()
    valid_smooth = a_smooth.dropna()

    if len(valid_raw) > 0 and len(valid_smooth) > 0:
        raw_std_all = valid_raw.std()
        smooth_std_all = valid_smooth.std()
        noise_reduction = (1 - smooth_std_all / raw_std_all) * 100

        print(f"原始加速度标准差: {raw_std_all:.6f}")
        print(f"平滑后加速度标准差: {smooth_std_all:.6f}")
        print(f"噪音降低: {noise_reduction:.2f}%")
        print(f"{'='*60}")

    plt.show()


def test_multiple_symbols(symbols_data, v_period=20, a_period=10, smooth_window=5):
    """
    批量测试多个标的

    参数:
        symbols_data: dict, {symbol_name: DataFrame}
        v_period: int, 速度周期
        a_period: int, 加速度周期
        smooth_window: int, 平滑窗口
    """
    for symbol_name, df in symbols_data.items():
        print(f"\n正在分析 {symbol_name}...")
        try:
            plot_acceleration_comparison(df, symbol_name, v_period, a_period, smooth_window)
        except Exception as e:
            print(f"分析 {symbol_name} 时出错: {e}")


if __name__ == "__main__":
    # 示例：加载本地数据并测试
    import sys
    sys.path.append('.')
    from utils import load_data, load_config

    # 加载配置
    data_config = load_config('./data_config.yaml')
    if data_config is None:
        print("无法加载 data_config.yaml")
        sys.exit(1)

    # 测试几个代表性标的
    test_symbols = {
        '纳斯达克ETF': '513100',
        '沪深300ETF': '510300',
        '黄金ETF': '518880'
    }

    print(f"{'='*80}")
    print(f"加速度平滑效果对比测试")
    print(f"{'='*80}")

    symbols_data = {}
    for name, code in test_symbols.items():
        df = load_data(
            symbol=code,
            data_path='./data/',
            file_start_date=data_config['fetch']['start_date'],
            file_end_date=data_config['fetch']['end_date'],
            file_format='parquet',
            backtest_start_date='20200101',
            backtest_end_date='20260116'
        )
        if df is not None and not df.empty:
            symbols_data[name] = df
            print(f"已加载 {name}: {len(df)} 条数据")
        else:
            print(f"加载 {name} 失败")

    # 执行测试
    if symbols_data:
        test_multiple_symbols(
            symbols_data,
            v_period=20,      # 20日收益率作为速度
            a_period=10,      # 10日速度差作为加速度
            smooth_window=5   # 5日EMA平滑
        )
    else:
        print("没有可用的数据")
