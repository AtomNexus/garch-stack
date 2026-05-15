# 模型参数说明

## GJR-GARCH(1,1)-t

GJR-GARCH（Glosten-Jagannathan-Runkle GARCH）模型在标准 GARCH 基础上加入了**非对称项**，能捕捉"杠杆效应"：

```
σ²_t = ω + α·ε²_{t-1} + γ·I_{t-1}·ε²_{t-1} + β·σ²_{t-1}
```

- `ω` (omega): 常数项
- `α` (alpha): ARCH 效应（过去冲击对当前波动率的影响）
- `γ` (gamma): 杠杆效应系数（坏消息比好消息对波动率影响更大）
- `β` (beta): GARCH 效应（波动率的持续性）
- `dist="t"`: Student-t 分布（捕捉肥尾）

**参数估计**：使用 `arch` Python 库，最大似然法。

## t-Copula

Copula 将边缘分布组合为联合分布，t-Copula 能捕捉**上下尾相关性**（市场下跌/上涨时的联动效应）：

```
C_ν,Σ(u₁, u₂) = T_ν,Σ(T_ν⁻¹(u₁), T_ν⁻¹(u₂))
```

- `ν` (nu): t-Copula 自由度（越小 → 尾相关越强）
- `Σ`: 相关矩阵（由标准化残差的皮尔逊相关近似）

## Monte Carlo 模拟

1. 从 t-Copula 采样 `n` 个均匀边缘 `u ~ C`
2. 转换为各指数的标准残差 `z = T_ν⁻¹(u)`
3. 叠加边缘分布均值/标准差，还原模拟收益
4. 按权重加权得到组合收益分布

**模拟次数**：15,000（精度与速度的平衡）
**置信度**：95%（VaR 计算的业界标准）

## VaR / CVaR

- **VaR (Value at Risk)**：`100×(1-confidence)%` 分位数
  - 例如 95% VaR = -2.3% → 有 5% 的概率日损失超过 2.3%
- **CVaR (Conditional VaR)**：超过 VaR 部分的平均损失（Expected Shortfall）
  - 比 VaR 更保守，衡量尾部风险的期望损失

## 参考资料

- Engle & M. Joof (2022). *GARCH Models: Structure, Statistical Inference and Financial Applications*
- Joe (2014). *Dependence Modeling with Copulas*
- Baostock API: https://www.baostock.com
- arch 库文档: https://arch.readthedocs.io
