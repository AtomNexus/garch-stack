# A股风险量化 · GARCH Stack

A 股三大指数（CSI300 / CSI500 / GEM）的每日风险量化 Pipeline。

```
数据采集 → GJR-GARCH(1,1)-t 边缘分布 → t-Copula 联合依赖结构
→ Monte Carlo 模拟 → Daily VaR / CVaR → 可视化报告
```

## 目录结构

```
garch-stack/
├── SKILL.md              # 方法论文档
├── scripts/
│   └── garch_stack.py    # Pipeline 主脚本
├── templates/
│   └── report_template.html   # HTML 报告模板
└── references/
    └── model_notes.md    # 模型参数说明
```

## 安装依赖

```bash
pip install pandas numpy scipy arch statsmodels matplotlib baostock
```

## 数据源

| 数据源 | 用途 | 备注 |
|--------|------|------|
| Baostock | A股日线（主力） | ✅ 免费，无需 Key |
| Tushare Pro | 备用数据 | 需用户自填 Token |
| Twelve Data | 美股/外汇 | 需用户自填 Key |

> ⚠️ **重要**：所有 API Key 通过 `config_local.py` 本地管理，**不提交到 GitHub**。

## 配置方式

```bash
# 创建本地配置（不会被 git 跟踪）
cp config_local.py.example config_local.py
# 编辑 config_local.py，填入你的 API Key
```

## 快速运行

```bash
cd scripts
python garch_stack.py --indices CSI300 CSI500 GEM
# 输出: results/var_cvar_YYYYMMDD.csv + PNG 图表
```

## 模型说明

**边缘分布：** GJR-GARCH(1,1) + Student-t 分布
**联合分布：** t-Copula（描述上下尾相关性）
**模拟：** 15,000 次 Monte Carlo

**输出指标：**
- `var_95`：95% Daily VaR（最大损失）
- `cvar_95`：95% Daily CVaR（平均超额损失）
- `copula_df`：t-Copula 自由度（尾相关强度）

## 资产相关性（参考值）

| 指数对 | 相关系数 |
|--------|---------|
| CSI300 ↔ GEM | ≈ 0.82 |
| CSI500 ↔ CSI300 | ≈ 0.02 |
| CSI500 ↔ GEM | ≈ 0.02 |

CSI500 与大盘/成长指数几乎独立，适合做风险分散。

## 参考资料

- 边缘分布：`arch` 库 GJR-GARCH(1,1) + Student-t
- Copula 模拟：`scipy.stats.t` + 自定义相依结构
- Baostock 免费数据文档：https://www.baostock.com
