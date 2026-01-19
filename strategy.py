"""
策略模块
实现动量策略及回测逻辑（支持自适应波动率风控 + 闲置资金自动买债）
优化版本：引入EMA平滑和四象限加速度策略
"""
import pandas as pd
import numpy as np
from pathlib import Path


def calculate_momentum(df, period):
    """
    计算动量（过去N天的收益率）

    参数:
        df: DataFrame, ETF历史数据
        period: int, 计算周期

    返回:
        float: 动量值（收益率）
    """
    if df is None or len(df) < period:
        return None

    # 确保按日期排序
    df = df.sort_values('日期')

    # 检查数据完整性：确保有足够非空数据
    # 需要 period + 1 条数据才能计算 period 天的动量（T-1 和 T-period-1）
    prices = df['收盘'].dropna()
    if len(prices) < period + 1:
        return None

    # 获取period天前的收盘价和最新收盘价
    # 使用 iloc 确保精确获取指定位置的数据
    # 修正：使用 iloc[-(period+1)] 确保间隔正好是 period 个交易日
    current_price = prices.iloc[-1]
    past_price = prices.iloc[-(period + 1)]

    # 检查价格有效性（价格必须大于0）
    if pd.isna(current_price) or pd.isna(past_price) or past_price <= 0:
        return None

    # 计算动量（收益率）
    momentum = (current_price - past_price) / past_price
    return momentum


def calculate_v_and_a_smoothed(df, v_period, a_period, smooth_window=5):
    """
    计算平滑后的速度(V)和加速度(A)
    引入EMA平滑以降低二阶导数的随机噪音

    参数:
        df: DataFrame, 包含收盘价的ETF历史数据
        v_period: int, 速度计算周期 (n日收益率)
        a_period: int, 加速度计算周期 (m日前后的速度差)
        smooth_window: int, EMA平滑窗口（默认5天）

    返回:
        tuple: (v_now, a_now) - 当前速度和当前加速度
    """
    if df is None or len(df) < (v_period + a_period + smooth_window):
        return None, None

    try:
        # 1. 对价格进行平滑处理，消除微小噪音
        prices = df['收盘'].ewm(span=smooth_window, adjust=False).mean()

        # 2. 计算速度序列 (Rolling ROC)
        # V = (P_t - P_{t-v}) / P_{t-v}
        v_series = prices.pct_change(v_period)

        # 3. 计算加速度序列 (V的变化)
        # A = V_t - V_{t-a}
        a_series = v_series.diff(a_period)

        # 4. 获取最新的平滑值
        v_now = v_series.iloc[-1]
        a_now = a_series.iloc[-1]

        return v_now, a_now
    except Exception as e:
        print(f"计算速度和加速度时出错: {e}")
        return None, None


def calculate_volatility_z_score(price_series, vol_window, base_window):
    """
    计算波动率的Z-Score（自适应波动率）

    逻辑：
    1. 计算过去 vol_window 天的滚动波动率
    2. 比较当前波动率与过去 base_window 天的波动率均值和方差

    参数:
        price_series: Series, 价格序列
        vol_window: int, 滚动波动率计算窗口
        base_window: int, 波动率基准计算窗口

    返回:
        tuple: (z_score序列, 滚动波动率序列)
    """
    # 计算对数收益率
    rets = np.log(price_series / price_series.shift(1))

    # 滚动波动率 (年化)
    rolling_vol = rets.rolling(window=vol_window).std() * np.sqrt(252)

    # 计算波动率的基准（均值和标准差），注意要 shift(1) 避免用到当前数据（Look-ahead bias）
    # 我们看的是"过去 base_window 天"的波动率分布
    vol_mean = rolling_vol.rolling(window=base_window).mean().shift(1)
    vol_std = rolling_vol.rolling(window=base_window).std().shift(1)

    # 计算 Z-Score
    # (当前波动率 - 历史平均) / 历史标准差
    z_score = (rolling_vol - vol_mean) / vol_std

    return z_score, rolling_vol


def calculate_metrics_self(df, v_period, a_period, smooth_w, vol_w, base_w, ma_window):
    """
    为单个标的计算其自身的所有指标（回归标的自身逻辑）

    三道门槛：
    1. 均线门槛（自身 MA）：价格必须在自己的均线之上
    2. 加速度门槛（自身 A）：平滑后的加速度必须大于 0
    3. 波动率门槛（自身 Vol Z-Score）：自身的波动率没有出现异常飙升

    参数:
        df: DataFrame, 标的历史数据
        v_period: int, 速度计算周期
        a_period: int, 加速度计算周期
        smooth_w: int, EMA平滑窗口
        vol_w: int, 波动率计算窗口
        base_w: int, 波动率基准窗口
        ma_window: int, 均线窗口

    返回:
        dict: 包含 v, a, vol_z, price, ma 的字典，数据不足时返回 None
    """
    # 数据长度检查
    required_len = max(v_period + a_period + smooth_w, vol_w + base_w, ma_window) + 1
    if df is None or len(df) < required_len:
        return None

    try:
        # 1. 平滑价格与速度、加速度
        prices = df['收盘'].ewm(span=smooth_w, adjust=False).mean()
        v_series = prices.pct_change(v_period)
        a_series = v_series.diff(a_period)

        # 2. 自身波动率 Z-Score
        rets = np.log(df['收盘'] / df['收盘'].shift(1))
        rolling_vol = rets.rolling(window=vol_w).std() * np.sqrt(252)
        vol_mean = rolling_vol.rolling(window=base_w).mean().shift(1)
        vol_std = rolling_vol.rolling(window=base_w).std().shift(1)
        vol_z = (rolling_vol.iloc[-1] - vol_mean.iloc[-1]) / vol_std.iloc[-1]

        # 3. 均线计算
        ma = df['收盘'].rolling(window=ma_window).mean().iloc[-1]
        price = df['收盘'].iloc[-1]

        return {
            'v': v_series.iloc[-1],
            'a': a_series.iloc[-1],
            'vol_z': vol_z,
            'price': price,
            'ma': ma
        }
    except:
        return None


def momentum_backtest(all_data, strategy_config, benchmark_config, symbol_names=None):
    """
    动量策略回测（标的自身指标版本）

    核心逻辑：
    1. 每个标的通过自身三道门槛：MA、A>0、Vol Z-Score
    2. 在通过门槛的标的中，按动量速度V排序，选Top N
    3. Benchmark仅作为业绩评价参照，不参与策略信号

    参数:
        all_data: dict, ETF代码到DataFrame的映射
        strategy_config: dict, 策略配置
        benchmark_config: dict, 基准配置
        symbol_names: dict, ETF代码到名称的映射

    返回:
        dict: 回测结果，包括净值曲线、持仓记录、性能指标等
    """
    # === 1. 解析配置 ===
    momentum_period = strategy_config['momentum_period']
    top_n = strategy_config['top_n']
    rebalance_freq = strategy_config['rebalance_frequency']
    initial_capital = strategy_config['initial_capital']
    commission_rate = strategy_config.get('commission_rate', 0.0003)
    ma_window = strategy_config.get('ma_window', 60)

    # 加速度和平滑参数
    a_period = strategy_config.get('acceleration_period', 10)  # 加速度参考跨度
    smooth_window = strategy_config.get('smooth_window', 5)    # EMA平滑窗口

    # 风控参数（用于个股自身）
    rc_config = strategy_config.get('risk_control', {})
    bond_symbol = rc_config.get('bond_symbol', '511090')
    vol_window = rc_config.get('vol_window', 20)
    vol_base_window = rc_config.get('vol_base_window', 60)
    vol_threshold = rc_config.get('vol_z_score_threshold', 2.0)

    benchmark_symbol = benchmark_config.get('symbol', '510300')

    if symbol_names is None:
        symbol_names = {}

    print(f"{'='*50}")
    print(f"策略配置 (标的自身指标版):")
    print(f"  速度周期: {momentum_period}天 | 加速度周期: {a_period}天")
    print(f"  平滑窗口: EMA{smooth_window}")
    print(f"  持仓Top: {top_n} | 均线过滤: MA{ma_window}")
    print(f"  个股风控: 自身波动率Z-Score < {vol_threshold}")
    print(f"  备选债券: {symbol_names.get(bond_symbol, bond_symbol)}")
    print(f"{'='*50}")

    # === 2. 数据准备 ===
    # 确保债券数据存在
    if bond_symbol not in all_data:
        print(f"警告：缺少债券标的 {bond_symbol} 数据，选不到股票时将持有现金。")

    # 合并数据
    # 提取所有需要的列：日期 + 所有代码的收盘价
    # 先处理基准，作为主轴
    base_df = all_data[benchmark_symbol][['日期']].copy()
    base_df['日期'] = pd.to_datetime(base_df['日期'])
    base_df = base_df.sort_values('日期')

    # 迭代合并所有symbol
    for sym, df in all_data.items():
        temp = df[['日期', '收盘']].copy()
        temp['日期'] = pd.to_datetime(temp['日期'])
        temp = temp.rename(columns={'收盘': sym})
        base_df = base_df.merge(temp, on='日期', how='outer')

    base_df = base_df.sort_values('日期').reset_index(drop=True)
    base_df = base_df.ffill()  # 填充缺失值

    # 计算均线数据 (所有标的)
    ma_data = pd.DataFrame({'日期': base_df['日期']})
    if ma_window > 0:
        for sym in all_data.keys():
            if sym in base_df.columns:
                ma_data[sym] = base_df[sym].rolling(window=ma_window).mean()

    # 准备回测循环
    required_len = max(momentum_period, ma_window, vol_base_window) + 1
    if len(base_df) < required_len:
        print("数据长度不足")
        return None

    # === 3. 初始化账户 ===
    # 我们不再使用 current_cash 来存放大量资金，资金要么在 equity_positions，要么在 bond_positions
    # 初始状态：全部买入债券 (或者现金，第一天会立即调仓)
    # 为了简化，设初始现金，第一天逻辑会自动处理买入
    liquidity_cash = initial_capital
    positions = {}  # {symbol: shares}

    # 记录
    results = {'dates': [], 'portfolio_value': [], 'returns': [], 'benchmark_value': [], 'positions': []}
    log_data = {'date': [], 'mode': [], 'equity_ratio': [], 'vol_z': []}  # 详细日志

    start_idx = required_len
    last_rebalance_idx = -1

    # 初始化基准
    benchmark_start_idx = start_idx
    benchmark_shares = {}
    benchmark_type = benchmark_config.get('type', 'single')
    if benchmark_type == 'single' and benchmark_symbol in base_df.columns:
        price = base_df[benchmark_symbol].iloc[benchmark_start_idx]
        benchmark_shares[benchmark_symbol] = initial_capital / price
        print(f"使用 {benchmark_symbol} 作为基准（从策略起始日开始）")
    else:
        # 等权基准
        symbols = [col for col in base_df.columns if col != '日期']
        benchmark_weights = {symbol: 1/len(symbols) for symbol in symbols}
        for symbol in symbols:
            price = base_df[symbol].iloc[benchmark_start_idx]
            if pd.notna(price) and price > 0:
                benchmark_shares[symbol] = (initial_capital * benchmark_weights[symbol]) / price
        print(f"使用等权组合作为基准（从策略起始日开始）")

    # === 4. 回测循环 ===
    # 修复未来函数：信号在 T-1 日计算，交易在 T 日执行
    # 因此从 start_idx + 1 开始循环，用 i-1 的数据计算信号，i 的数据执行交易
    for i in range(start_idx + 1, len(base_df)):
        curr_date = base_df['日期'].iloc[i]
        calc_idx = i - 1  # 计算信号的索引（使用前一天的数据）

        # 4.1 获取交易价格（当天的收盘价）
        trade_prices = base_df.iloc[i].to_dict()  # {symbol: price}

        # 4.2 计算当前总资产净值（使用当天价格）
        total_assets = liquidity_cash
        for sym, shares in positions.items():
            price = trade_prices.get(sym)
            if pd.notna(price):
                total_assets += shares * price

        # 4.3 === 标的自身风控状态 ===
        # 不再使用市场风控，改为在选股时对每个标的进行自身风控检查
        # 因此这里不再需要 is_defensive 变量

        # 4.4 === 选股与调仓逻辑 ===

        # 判断是否需要调仓
        is_scheduled = (last_rebalance_idx == -1) or ((i - last_rebalance_idx) >= rebalance_freq)
        need_rebalance = is_scheduled

        # 只有在需要调仓时才进行复杂的动量计算
        if need_rebalance:
            target_symbols = []
            candidates = []

            # 使用新的 calculate_metrics_self 函数计算每个标的的自身指标
            equity_pool = [s for s in all_data.keys() if s != bond_symbol and s != benchmark_symbol]

            for s in equity_pool:
                # 获取计算日及其之前的数据（避免未来函数）
                sub_df = all_data[s][all_data[s]['日期'] <= base_df['日期'].iloc[calc_idx]]

                # 计算自身所有指标
                metrics = calculate_metrics_self(
                    sub_df,
                    v_period=momentum_period,
                    a_period=a_period,
                    smooth_w=smooth_window,
                    vol_w=vol_window,
                    base_w=vol_base_window,
                    ma_window=ma_window
                )

                if metrics is None:
                    continue

                # === 自身三道门槛 ===
                # 1. 价格在自身均线之上
                pass_ma = (ma_window == 0) or (metrics['price'] > metrics['ma'])

                # 2. 加速度 > 0 (第一或第四象限：加速上涨或减速下跌)
                pass_acceleration = metrics['a'] > 0

                # 3. 自身波动率 Z-Score 未超标
                pass_vol = pd.notna(metrics['vol_z']) and (metrics['vol_z'] < vol_threshold)

                # 三道门槛都通过，记录候选标的
                if pass_ma and pass_acceleration and pass_vol:
                    candidates.append((s, metrics['v']))

            # 按 V 排序，选 Top N
            if candidates:
                candidates_sorted = sorted(candidates, key=lambda x: x[1], reverse=True)
                target_symbols = [s for s, v in candidates_sorted[:top_n]]

            # === 执行交易（使用 i 当天的价格） ===
            # 如果选不到股票，全部买入债券

            if not target_symbols:
                equity_budget = 0
                bond_budget = total_assets
            else:
                equity_budget = total_assets
                bond_budget = 0

            # -- 第一步：卖出 --
            # 卖出不在目标池的股票，或者卖出债券以筹钱，或者卖出多余权重的股票
            # 为简化实现，采用"全清算再买入"逻辑的变体（只计算差额会更省手续费，但逻辑复杂）
            # 我们采用：先计算每个标的的目标市值，然后在此基础上调整

            current_holdings = list(positions.keys())

            # 目标持仓字典 {symbol: target_value}
            target_portfolio = {}

            # A. 债券目标
            if bond_budget > 0:
                target_portfolio[bond_symbol] = bond_budget

            # B. 股票目标
            if target_symbols:
                val_per_stock = equity_budget / len(target_symbols)
                for s in target_symbols:
                    target_portfolio[s] = val_per_stock

            # 执行调仓：对比 positions 和 target_portfolio
            # 1. 卖出多余的
            for s in current_holdings:
                curr_shares = positions[s]
                curr_val = curr_shares * trade_prices.get(s, 0)
                tgt_val = target_portfolio.get(s, 0)

                if curr_val > tgt_val:
                    # 卖出
                    sell_val = curr_val - tgt_val
                    liquidity_cash += sell_val * (1 - commission_rate)
                    positions[s] = tgt_val / trade_prices[s]
                    if positions[s] <= 0.001:
                        del positions[s]  # 清理碎股

            # 2. 买入不足的
            for s, tgt_val in target_portfolio.items():
                curr_shares = positions.get(s, 0)
                curr_val = curr_shares * trade_prices.get(s, 0)

                if curr_val < tgt_val:
                    # 买入
                    buy_val = tgt_val - curr_val
                    # 检查现金够不够（考虑手续费）
                    cost = buy_val * (1 + commission_rate)  # 估算

                    # 如果现金不够（可能因为价格波动误差），就用尽当前现金
                    if cost > liquidity_cash:
                        buy_val = liquidity_cash / (1 + commission_rate)

                    if buy_val > 0:
                        liquidity_cash -= buy_val * (1 + commission_rate)  # 实际扣款
                        new_shares = buy_val / trade_prices[s]
                        positions[s] = curr_shares + new_shares

            last_rebalance_idx = i

        # 4.6 === 记录当期结果 ===
        # 重新计算一次精确净值
        final_assets = liquidity_cash
        for s, shares in positions.items():
            final_assets += shares * trade_prices.get(s, 0)

        results['dates'].append(curr_date)
        results['portfolio_value'].append(final_assets)
        results['positions'].append(positions.copy())

        # 基准
        if benchmark_type == 'single' and benchmark_symbol in benchmark_shares:
            bench_val = benchmark_shares[benchmark_symbol] * base_df[benchmark_symbol].iloc[i]
        else:
            bench_val = sum(benchmark_shares[s] * base_df[s].iloc[i] for s in benchmark_shares if s in base_df.columns)
        results['benchmark_value'].append(bench_val)

        if len(results['portfolio_value']) > 1:
            ret = (final_assets - results['portfolio_value'][-2]) / results['portfolio_value'][-2]
            results['returns'].append(ret)
        else:
            results['returns'].append(0)

        # 记录日志
        log_data['date'].append(curr_date)
        # 记录当前持仓数量
        log_data['mode'].append(f"Hold_{len([s for s in positions.keys() if s != bond_symbol])}")
        log_data['equity_ratio'].append(1.0 if target_symbols else 0.0)
        log_data['vol_z'].append(0)  # 不再使用市场波动率

    # === 5. 结算与返回 ===
    # 将日志转为DF并保存（可选）
    log_df = pd.DataFrame(log_data)
    Path('./results').mkdir(parents=True, exist_ok=True)
    log_df.to_csv('./results/strategy_log_advanced.csv', index=False)
    print(f"策略日志已保存至: ./results/strategy_log_advanced.csv")

    results['metrics'] = calculate_performance_metrics(
        results['portfolio_value'], results['returns'], results['benchmark_value'],
        initial_capital, benchmark_config.get('type'), benchmark_symbol
    )

    return results


def calculate_performance_metrics(portfolio_values, returns, benchmark_values, initial_capital, benchmark_type='equal_weight', benchmark_symbol=None):
    """
    计算策略性能指标

    参数:
        portfolio_values: list, 组合净值序列
        returns: list, 日收益率序列
        benchmark_values: list, 基准净值序列
        initial_capital: float, 初始资金
        benchmark_type: str, 基准类型
        benchmark_symbol: str, 基准ETF代码

    返回:
        dict: 性能指标
    """
    if not portfolio_values or not returns:
        return {}

    portfolio_values = np.array(portfolio_values)
    returns = np.array(returns)
    benchmark_values = np.array(benchmark_values)

    # 确定基准名称
    if benchmark_type == 'single' and benchmark_symbol:
        benchmark_name = f"{benchmark_symbol}（基准）"
    else:
        benchmark_name = "等权基准"

    # 总收益率
    total_return = (portfolio_values[-1] - initial_capital) / initial_capital
    benchmark_return = (benchmark_values[-1] - initial_capital) / initial_capital

    # 年化收益率（假设252个交易日）
    n_days = len(portfolio_values)
    years = n_days / 252
    annual_return = (portfolio_values[-1] / initial_capital) ** (1 / years) - 1
    benchmark_annual_return = (benchmark_values[-1] / initial_capital) ** (1 / years) - 1

    # 波动率
    volatility = np.std(returns) * np.sqrt(252)

    # 夏普比率（假设无风险利率为0）
    sharpe_ratio = annual_return / volatility if volatility > 0 else 0

    # 最大回撤
    cummax = np.maximum.accumulate(portfolio_values)
    drawdowns = (portfolio_values - cummax) / cummax
    max_drawdown = np.min(drawdowns)

    # 基准最大回撤
    benchmark_cummax = np.maximum.accumulate(benchmark_values)
    benchmark_drawdowns = (benchmark_values - benchmark_cummax) / benchmark_cummax
    benchmark_max_drawdown = np.min(benchmark_drawdowns)

    # 胜率
    win_rate = np.sum(returns > 0) / len(returns) if len(returns) > 0 else 0

    return {
        'total_return': total_return,
        'benchmark_total_return': benchmark_return,
        'annual_return': annual_return,
        'benchmark_annual_return': benchmark_annual_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'benchmark_max_drawdown': benchmark_max_drawdown,
        'win_rate': win_rate,
        'final_value': portfolio_values[-1],
        'benchmark_final_value': benchmark_values[-1],
        'n_days': n_days,
        'n_trades': len([r for r in returns if r != 0]),
        'benchmark_name': benchmark_name
    }
