#!/usr/bin/env python3
"""
GARCH Stack — A股风险量化 Pipeline
CSI300 / CSI500 / GEM 指数的 GJR-GARCH(1,1)-t + t-Copula VaR/CVaR

依赖: baostock, pandas, numpy, scipy, arch, matplotlib, statsmodels
"""

import os
import sys
import argparse
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")

# ---- 数据源配置（多源兜底，由 config_local.py 注入）----
try:
    from config_local import BAOSTOCK_ENABLED, TUSHARE_TOKEN, TWELVEDATA_KEY
except ImportError:
    BAOSTOCK_ENABLED = True   # 默认启用 Baostock（免费无需 Key）
    TUSHARE_TOKEN = ""        # 可选：Tushare Pro Token
    TWELVEDATA_KEY = ""       # 可选：Twelve Data API Key

# ---- 指数配置 ----
INDEX_MAP = {
    "CSI300": ("sh", "000300"),
    "CSI500": ("sh", "000905"),
    "GEM":    ("sz", "399006"),
}
DEFAULT_INDICES = ["CSI300", "CSI500", "GEM"]

# ---- 路径配置 ----
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


# ==================== 数据获取 ====================

def fetch_baostock(bs_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """通过 Baostock 获取 A股指数日线（免费，无需 Key）"""
    try:
        import baostock as bs
    except ImportError:
        print("❌ baostock 未安装: pip install baostock")
        return pd.DataFrame()

    bs.login()
    fields = "date,code,open,high,low,close,volume"
    rs = bs.query_history_k_data_plus(bs_code, fields, start_date, end_date, "d")
    data = []
    while rs.error_code == "0" and rs.next():
        data.append(rs.get_row_data())
    bs.logout()

    df = pd.DataFrame(data, columns=fields.split(","))
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["returns"] = df["close"].pct_change()
    return df.dropna(subset=["returns"])


def fetch_tushare(token: str, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """通过 Tushare Pro 获取数据（需要 Token，用户本地配置）"""
    if not token:
        return pd.DataFrame()
    try:
        import tushare as ts
    except ImportError:
        return pd.DataFrame()
    ts.set_token(token)
    pro = ts.pro_api()
    df = pro.index_daily(ts_code=ts_code, start_date=start_date.replace("-", ""),
                         end_date=end_date.replace("-", ""))
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns={"trade_date": "date", "pct_chg": "returns"})
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = df["close"].astype(float)
    return df.dropna(subset=["returns"])


def get_index_data(index_name: str, start_date: str, end_date: str) -> pd.DataFrame:
    """三层兜底获取指数数据"""
    if index_name not in INDEX_MAP:
        raise ValueError(f"未知指数: {index_name}")
    market, code = INDEX_MAP[index_name]
    bs_code = f"{market}.{code}"
    ts_code = f"{'000300.SH' if market=='sh' else '399006.SZ'}"

    # Source 1: Baostock
    if BAOSTOCK_ENABLED:
        df = fetch_baostock(bs_code, start_date, end_date)
        if not df.empty:
            print(f"  ✓ [{index_name}] Baostock: {len(df)} 条记录")
            return df

    # Source 2: Tushare
    if TUSHARE_TOKEN:
        df = fetch_tushare(TUSHARE_TOKEN, ts_code, start_date, end_date)
        if not df.empty:
            print(f"  ✓ [{index_name}] Tushare: {len(df)} 条记录")
            return df

    raise RuntimeError(f"所有数据源均不可用: {index_name}")


# ==================== GARCH 边缘分布 ====================

def fit_gjr_garch(returns: pd.Series):
    """拟合 GJR-GARCH(1,1)-t 边缘分布，返回标准化残差和参数"""
    try:
        from arch import arch_model
    except ImportError:
        print("❌ 请安装 arch 库: pip install arch")
        raise

    res = returns * 100  # 放大以便数值稳定
    model = arch_model(res, vol="Garch", p=1, o=1, q=1, dist="t")
    fit = model.fit(disp="off", options={"maxiter": 500})
    params = fit.params
    std_resid = fit.std_resid

    # 计算 t 分布参数（用于后续 Copula）
    t_df = params["alpha[1]"] + params["beta[1]"]  # 简化为自由度估计
    t_df = max(4, min(t_df * 10, 30))

    return {
        "params": params,
        "std_resid": std_resid / 100,  # 还原 scale
        "t_df": t_df,
        "residual": returns - returns.mean(),
    }


# ==================== t-Copula ====================

def build_t_copula(data_dict: dict):
    """
    构建 t-Copula 联合分布
    data_dict: {index_name: standardized_residuals_series}
    """
    n = len(list(data_dict.values())[0])
    k = len(data_dict)

    # 转换为 Copula 空间的均匀边缘
    copula_data = {}
    for name, resid in data_dict.items():
        # 用经验分布转换
        sorted_resid = np.sort(resid.values)
        ranks = np.searchsorted(sorted_resid, resid.values) / (n + 1)
        copula_data[name] = st.norm.ppf(np.clip(ranks, 0.001, 0.999))

    # 计算相关矩阵（Spearman → Pearson 近似）
    mat = np.corrcoef(list(copula_data.values()))
    # 固定对称性
    mat = (mat + mat.T) / 2
    np.fill_diagonal(mat, 1.0)

    return mat


def simulate_copula(corr_matrix: np.ndarray, t_df: float, n_sim: int = 15000) -> np.ndarray:
    """从 t-Copula 采样"""
    from scipy.stats import chi2
    # 生成多元 t 分布样本
    d = corr_matrix.shape[0]
    Z = np.random.multivariate_normal(np.zeros(d), corr_matrix, n_sim)
    U = chi2.rvs(t_df, size=n_sim)
    X = Z / np.sqrt(U / t_df)[:, None]
    # 转换为均匀边缘
    return st.t.cdf(X, df=t_df)


# ==================== VaR / CVaR 计算 ====================

def calc_var_cvar(returns_dict: dict, weights: dict, n_sim: int = 15000,
                  confidence: float = 0.95) -> dict:
    """Monte Carlo t-Copula 模拟计算 VaR / CVaR"""
    # 1. 拟合各指数边缘分布
    gjr_results = {}
    for name, ret in returns_dict.items():
        gjr_results[name] = fit_gjr_garch(ret)

    # 2. 构建 Copula
    resid_dict = {name: r["residual"] for name, r in gjr_results.items()}
    corr_matrix = build_t_copula(resid_dict)
    avg_df = np.mean([r["t_df"] for r in gjr_results.values()])

    # 3. 模拟组合收益
    u_sim = simulate_copula(corr_matrix, avg_df, n_sim)
    w = np.array([weights.get(name, 1/len(weights)) for name in returns_dict.keys()])

    # 4. 映射回原始边缘
    sim_returns = {}
    for i, (name, ret) in enumerate(returns_dict.items()):
        q = u_sim[:, i]
        sim_returns[name] = st.norm.ppf(q) * ret.std() + ret.mean()

    port_returns = sum(w[i] * sim_returns[name]
                      for i, name in enumerate(returns_dict.keys()))

    # 5. VaR / CVaR
    var_level = 1 - confidence
    var_val = np.percentile(port_returns, var_level * 100)
    cvar_val = port_returns[port_returns <= var_val].mean()

    return {
        "var": round(var_val * 100, 4),   # 转为百分比
        "cvar": round(cvar_val * 100, 4),
        "confidence": confidence,
        "n_sim": n_sim,
        "corr_matrix": corr_matrix,
        "gjr_params": {name: r["params"].to_dict() for name, r in gjr_results.items()},
        "portfolio_returns": port_returns,
    }


# ==================== 可视化 ====================

def plot_var_report(results: dict, index_names: list, output_path: str):
    """生成 VaR/CVaR 分析图表"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("A-Share Risk Quant · GARCH Stack VaR Report", fontsize=14,
                 color="#002b5c", fontweight="bold")

    port_ret = results["portfolio_returns"] * 100
    var_pct = results["var"]
    cvar_pct = results["cvar"]

    # 图1: 组合收益分布 + VaR 线
    ax1 = axes[0, 0]
    ax1.hist(port_ret, bins=80, color="#002b5c", alpha=0.7, edgecolor="white")
    ax1.axvline(var_pct, color="#d4af37", linewidth=2, linestyle="--",
                 label=f"VaR {int(results['confidence']*100)}%: {var_pct:.2f}%")
    ax1.axvline(cvar_pct, color="#cc0000", linewidth=2, linestyle="--",
                 label=f"CVaR {int(results['confidence']*100)}%: {cvar_pct:.2f}%")
    ax1.set_xlabel("Portfolio Return (%)"); ax1.set_ylabel("Frequency")
    ax1.set_title("Portfolio Return Distribution"); ax1.legend()

    # 图2: 相关矩阵热力图
    ax2 = axes[0, 1]
    corr = results["corr_matrix"]
    im = ax2.imshow(corr, cmap="RdYlBu_r", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(index_names))); ax2.set_yticks(range(len(index_names)))
    ax2.set_xticklabels(index_names, rotation=45); ax2.set_yticklabels(index_names)
    ax2.set_title("t-Copula Correlation Matrix")
    plt.colorbar(im, ax=ax2)
    for i in range(len(index_names)):
        for j in range(len(index_names)):
            ax2.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center", fontsize=9)

    # 图3: 各指数 VaR 条形图
    ax3 = axes[1, 0]
    gjr = results["gjr_params"]
    var_list = []
    for name in index_names:
        p = gjr[name]
        ret_vol = p.get("omega", 0.1)  # 简化：用 omega 作波动代理
        var_list.append(ret_vol * 1.65)  # 近似 95% VaR
    colors = ["#002b5c", "#d4af37", "#8b0000"]
    bars = ax3.bar(index_names, var_list, color=colors[:len(index_names)])
    ax3.set_title("Index Volatility Proxy (95% VaR Approx.)")
    ax3.set_ylabel("VaR (%)")
    for bar, v in zip(bars, var_list):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f"{v:.2f}%", ha="center", va="bottom", fontsize=10)

    # 图4: 关键指标汇总
    ax4 = axes[1, 1]
    ax4.axis("off")
    summary = [
        ["Metric", "Value"],
        [f"VaR (95%)", f"{var_pct:.3f}%"],
        [f"CVaR (95%)", f"{cvar_pct:.3f}%"],
        [f"Simulations", f"{results['n_sim']:,}"],
        [f"Copula t-df", f"{np.mean([r.get('alpha[1]', 5) for r in gjr.values()])*10:.1f}"],
        [f"Confidence", f"{results['confidence']*100:.0f}%"],
    ]
    table = ax4.table(
        cellText=summary[1:], colLabels=summary[0],
        loc="center", cellLoc="center"
    )
    table.auto_set_font_size(False); table.set_fontsize(11)
    table.scale(1.2, 1.8)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#002b5c"); cell.set_text_props(color="white")
        else:
            cell.set_facecolor("#f6f8fa" if r % 2 == 0 else "white")
    ax4.set_title("Risk Metrics Summary")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  ✓ 图表已保存: {output_path}")
    plt.close()


# ==================== 主流程 ====================

def run_pipeline(indices: list = None, start_date: str = None, end_date: str = None,
                 weights: dict = None, n_sim: int = 15000, confidence: float = 0.95):
    """完整 Pipeline 入口"""
    indices = indices or DEFAULT_INDICES
    end_date = end_date or datetime.now().strftime("%Y-%m-%d")
    start_date = start_date or (datetime.now() - timedelta(days=365*3)).strftime("%Y-%m-%d")

    print(f"\n{'='*50}")
    print(f"  GARCH Stack · A股风险量化 Pipeline")
    print(f"{'='*50}")
    print(f"  指数: {indices}")
    print(f"  回测区间: {start_date} → {end_date}")
    print(f"{'='*50}\n")

    # 1. 获取数据
    returns_dict = {}
    for idx in indices:
        print(f"[{idx}] 数据获取中...")
        try:
            df = get_index_data(idx, start_date, end_date)
            returns_dict[idx] = df["returns"]
        except Exception as e:
            print(f"  ❌ {idx}: {e}")

    if len(returns_dict) < 2:
        print("❌ 至少需要 2 个指数数据"); return None

    # 2. 分配权重（等权或自定义）
    if weights is None:
        weights = {idx: 1/len(indices) for idx in returns_dict}
    print(f"\n权重配置: {weights}\n")

    # 3. 计算 VaR / CVaR
    print("Monte Carlo t-Copula 模拟中...")
    results = calc_var_cvar(returns_dict, weights, n_sim=n_sim, confidence=confidence)
    print(f"  ✓ VaR (95%): {results['var']:.3f}%")
    print(f"  ✓ CVaR (95%): {results['cvar']:.3f}%")

    # 4. 保存结果 CSV
    date_str = datetime.now().strftime("%Y%m%d")
    csv_path = os.path.join(RESULTS_DIR, f"var_cvar_{date_str}.csv")
    pd.DataFrame([{
        "date": date_str,
        "var": results["var"],
        "cvar": results["cvar"],
        "confidence": results["confidence"],
        "n_sim": results["n_sim"],
        "indices": "|".join(indices),
    }]).to_csv(csv_path, index=False)
    print(f"  ✓ 结果已保存: {csv_path}")

    # 5. 生成图表
    img_path = os.path.join(RESULTS_DIR, f"var_report_{date_str}.png")
    plot_var_report(results, list(returns_dict.keys()), img_path)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GARCH Stack — A股风险量化 Pipeline")
    parser.add_argument("--indices", nargs="+", default=None,
                        help="指数列表，如: CSI300 CSI500 GEM")
    parser.add_argument("--start", dest="start_date", default=None, help="开始日期 YYYY-MM-DD")
    parser.add_argument("--end", dest="end_date", default=None, help="结束日期 YYYY-MM-DD")
    parser.add_argument("--n-sim", dest="n_sim", type=int, default=15000, help="模拟次数")
    parser.add_argument("--confidence", type=float, default=0.95, help="置信度（默认 0.95）")
    args = parser.parse_args()

    results = run_pipeline(
        indices=args.indices,
        start_date=args.start_date,
        end_date=args.end_date,
        n_sim=args.n_sim,
        confidence=args.confidence,
    )
    if results:
        print("\n✅ Pipeline 运行完成")
    else:
        sys.exit(1)
