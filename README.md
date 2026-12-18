# Risk-Adjusted Lending & Dynamic Pricing Engine

End-to-end credit risk modeling, borrower-level dynamic APR pricing, correlated portfolio stress testing, and convex tail-risk optimization built on **1,249,246 resolved Lending Club loans (2012–2017)**.

Instead of modeling default probability, interest-rate pricing, and capital allocation in silos, this pipeline links all three under strict chronological out-of-time validation: calibrated PD/LGD predictions feed an amortized cash-flow pricing optimizer, whose accepted portfolio is stress-tested via 10,000 Vasicek Gaussian copula simulations and trimmed with Rockafellar–Uryasev CVaR optimization.

> **Executive Pitch Deck:** [`slides/Risk_Adjusted_Lending_Pitch_Deck.pdf`](slides/Risk_Adjusted_Lending_Pitch_Deck.pdf) — 9-slide interview deck covering methodology, validation, backtest results, and production governance.

---

## Key Results (2017 Out-of-Time Test)

| Metric | Baseline / Unconstrained | Engine / CVaR-Optimal | Impact |
| :--- | :---: | :---: | :---: |
| **PD Discrimination (Gini / KS)** | 0.3461 / 0.2485 (WoE + Logistic) | 0.4039 / 0.2917 (LightGBM, uncal.) | **+0.0578 Gini / +0.0432 KS** |
| **PD Calibration (Mean PD vs. 23.13% Actual)** | 18.08% (Brier 0.1647) | 23.14% (Brier 0.1618, isotonic) | **+5.06 pp bias fixed** |
| **Expected Profit (Pricing Backtest)** | -$144.13M (Historical) / +$18.56M (Cutoff) | **+$37.97M** (at 90.0% approval) | **2.05× cutoff profit (+$19.41M)** |
| **Return on Funded Volume** | -9.11% (Historical) / +5.88% (Cutoff) | **+8.60%** | **+17.71 pp vs. status quo** |
| **99% Gross-Loss CVaR (10,000 sims)** | $134.83M | **$101.12M** | **-25.0% tail risk** |
| **Allocated Capital / Return on Capital** | $441.72M / 8.53% | **$336.44M / 8.56%** | **-$105.28M capital / +0.03 pp RoC** |

*All financial results represent out-of-time backtested **expected** values under modeling assumptions detailed in [Known Limitations & Production Roadmap](#known-limitations--production-roadmap).*

---

## Methodology & Findings

### 1. Leakage-Free Data Pipeline & Temporal Audit
Loans are split chronologically to prevent future information leakage and mirror real underwriting deployment. Train-only P1/P99 winsorization handles extreme outliers (e.g., `annual_inc` up to $10.99M in test; `dti` capped from 999.0), and PD models exclude post-pricing/target-leaking variables (`int_rate`, `grade`, `sub_grade`), keeping **21 PD-only features**.

| Split | Origination Years | Resolved Loans | Observed Default Rate | Avg. LGD (if Default) | Mean Historical APR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 2012 | 53,367 | 16.20% | 94.16% | 13.64% |
| **Train** | 2013 | 134,804 | 15.60% | 93.01% | 14.53% |
| **Train** | 2014 | 223,103 | 18.45% | 93.06% | 13.66% |
| **Train** | 2015 | 375,546 | 20.19% | 93.44% | 12.39% |
| **Calibration / Val** | 2016 | 293,105 | 23.29% | 93.65% | 13.09% |
| **Out-of-Time Test** | 2017 | 169,321 | 23.13% | 94.44% | 13.92% |
| **Total** | **2012–2017** | **1,249,246** | — | — | — |

- **Population Stability Index (PSI, Train vs. Test):** `revol_util` shows moderate drift (`0.1475`); all other monitored numeric features remain stable (`< 0.1`, e.g., `int_rate` `0.0933`, `revol_bal` `0.0340`, `loan_amnt` `0.0333`, `fico_mean` `0.0297`).

![Lending Club Resolved Loans and Default Rate Drift (2012–2017)](reports/dq_temporal_drift.png)

---

### 2. PD / LGD Modeling, Calibration & Explainability
LightGBM PD and LGD models are benchmarked against a WoE + Logistic Regression baseline on the 2017 out-of-time cohort. Because raw default probabilities underpredict the higher 2016–2017 default regime, **isotonic calibration** is fitted strictly on 2016 validation data to preserve ranking while restoring probability calibration for pricing.

| Model | ROC-AUC | Gini | KS Stat | Brier Score | Mean Pred. PD | Actual DR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Baseline (WoE + Logistic) | 0.6731 | 0.3461 | 0.2485 | 0.1698 | 17.29% | 23.13% |
| 2. LightGBM (Uncalibrated) | **0.7019** | **0.4039** | **0.2917** | 0.1647 | 18.08% | 23.13% |
| 3. LightGBM (Isotonic Calibrated) | 0.7018 | 0.4036 | 0.2913 | **0.1618** | **23.14%** | 23.13% |

- **Top Information Value (IV) Features:** `fico_mean` / `fico_range_low` / `fico_range_high` (`0.1145`), `dti` (`0.0747`), `verification_status` (`0.0521`), `loan_amnt` (`0.0349`), `annual_inc` (`0.0318`).
- **Explainability:** SHAP TreeExplainer on a 5,000-loan 2017 test sample identifies `term`, `fico_range_low`, `loan_amnt`, `annual_inc`, and `dti` as primary risk drivers and supports auditable local adverse-action reason codes.

| Probability Calibration (2017 OOT) | Global Risk Drivers (SHAP) |
| :---: | :---: |
| ![PD Calibration Curve](reports/pd_calibration_curve.png) | ![SHAP Summary](reports/pd_shap_summary.png) |

---

### 3. Amortized Dynamic Pricing Backtest (2017 OOT)
For each loan, APR $r_i \in [5.0\%, 31.0\%]$ is optimized to maximize unconditional expected profit using calibrated PD/LGD, exact amortized cash flows, funding cost $c_f = 4.5\%/\text{yr}$, and price-elastic acceptance probability. Applications with maximum expected profit $\le \$0$ are declined.

| Strategy | Approval Rate | Exp. Funded Loans | Avg. Offered APR | Portfolio Exp. PD | Total Exp. Profit | Return on Funded Vol. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Historical Pricing (Status Quo) | 100.0% | 110,748 | 13.92% | 23.01% | -$144.13M | -9.11% |
| 2. Risk Cutoff + Historical Rate | 22.5% | 22,808 | 16.12% | 14.00% | +$18.56M | +5.88% |
| **3. Dynamic Pricing Engine (Optimal $r^*$)** | **90.0%** | **31,392** | **20.91%** | **16.68%** | **+$37.97M** | **+8.60%** |

- **vs. Risk Cutoff Baseline:** `2.05×` expected profit (`+$19.41M` incremental) and `+8,584` expected funded loans (`+37.6%`).
- **Elasticity Sensitivity (±20%):** Remains profitable across low, base, and high price-elasticity scenarios (`+$32.00M` to `+$47.89M` expected profit).

![Individual Profit Optimization Curve and Dynamic vs Historical APR by Grade](reports/pricing_optimization_charts.png)

---

### 4. Correlated Stress Testing & CVaR Optimization
A **Vasicek single-factor Gaussian copula** with Basel II/III retail asset correlations ($\rho_i \in [0.03, 0.16]$) simulates correlated defaults across **10,000 Monte Carlo scenarios** for three macro regimes: Baseline ($Z \sim N(0,1)$, LGD $1.00\times$), Mild Recession ($Z \sim N(-1,1)$, LGD $1.03\times$), and Severe Macro Shock ($Z \sim N(-2,1)$, LGD $1.06\times$).

| Macro Regime | Exp. Profit | Exp. Loss | 95% VaR | 99% VaR | 99% ES / CVaR | Unexpected Loss 99% | Prob. Net Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Economy ($Z \sim N(0,1)$) | $37.67M | $77.17M | $109.41M | $125.65M | $134.83M | $48.48M | 8.8% |
| Mild Recession ($Z \sim N(-1,1)$) | $6.80M | $99.37M | $137.44M | $154.37M | $163.26M | $55.00M | 39.5% |
| **Severe Macro Shock ($Z \sim N(-2,1)$)** | **-$28.35M** | **$125.25M** | **$168.50M** | **$187.91M** | **$196.88M** | **$62.65M** | **78.5%** |

- **Convergence Check:** Baseline Monte Carlo expected profit (`$37.67M`) converges within **0.8%** of the analytical expected profit (`$37.97M`).
- **Severe Shock Impact:** 99% Credit VaR jumps `+$62.26M` (`+49.6%`), 99% Unexpected Loss ($\text{VaR}_{99} - \text{EL}$) rises `+$14.17M` (`+29.2%`), and probability of net portfolio loss shifts from `8.8%` to `78.5%`.

![Simulated Credit Loss and Net P&L Distributions](reports/quant_stress_loss_distributions.png)

Using **Rockafellar–Uryasev convex CVaR optimization** in `CVXPY`, grade-level allocation weights $0 \le w_g \le 1$ maximize expected profit subject to 99% gross-loss CVaR $\le 75\%$ of the unconstrained level (`$134.83M` → `$101.12M`).

| Credit Grade | Available Demand | Optimal Alloc. (%) | Allocated Capital | Unopt. Exp. Profit | Opt. Exp. Profit | Implied Unopt. RoC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A | $63.94M | 100.0% | $63.94M | $3.29M | $3.29M | 5.15% |
| B | $94.39M | 100.0% | $94.39M | $6.26M | $6.26M | 6.63% |
| **C** | **$127.77M** | **17.6%** | **$22.49M** | **$10.74M** | **$1.89M** | **8.41%** |
| D | $78.45M | 100.0% | $78.45M | $7.51M | $7.51M | 9.57% |
| E | $45.15M | 100.0% | $45.15M | $5.35M | $5.35M | 11.85% |
| F | $18.98M | 100.0% | $18.98M | $2.64M | $2.64M | 13.91% |
| G | $13.03M | 100.0% | $13.03M | $1.88M | $1.88M | 14.43% |

- **Portfolio Trade-Off:** Funded capital declines `-$105.28M` (`-23.8%`, entirely from Grade C: `$127.77M` → `$22.49M`), expected profit moves from `$37.67M` to `$28.81M` (`-23.5%` vs. `-25.0%` tail-risk cut), and **Return on Capital edges up from `8.53%` to `8.56%` (`+0.03 pp`)**. Grades F and G stay fully allocated due to higher RoC (`13.91%–14.43%`) and lower Basel retail asset correlations—motivating explicit concentration caps in production.

![Portfolio CVaR Efficient Frontier and Grade Capital Allocation](reports/quant_efficient_frontier.png)

---

## Repository Structure

```text
risk-adjusted-lending-engine/
├── notebooks/                           # 4 modular notebooks (fixed seed 42):
│                                        #   1) ETL & temporal drift audit
│                                        #   2) LightGBM PD/LGD, calibration & SHAP
│                                        #   3) Dynamic APR pricing backtest
│                                        #   4) Vasicek Monte Carlo & CVXPY CVaR optimization
├── reports/
│   ├── dq_missing_report.csv
│   ├── dq_outlier_report.csv
│   ├── dq_psi_report.csv
│   ├── dq_yearly_drift.csv
│   ├── dq_temporal_drift.png
│   ├── pd_iv_summary.csv
│   ├── pd_model_comparison.csv
│   ├── pd_calibration_curve.png
│   ├── pd_shap_summary.png
│   ├── pricing_backtest_summary.csv
│   ├── pricing_optimization_charts.png
│   ├── quant_stress_test_summary.csv
│   ├── quant_stress_loss_distributions.png
│   ├── quant_optimal_allocation.csv
│   └── quant_efficient_frontier.png
├── slides/
│   └── Risk_Adjusted_Lending_Pitch_Deck.pdf   # Executive 9-slide pitch deck
├── requirements.txt
├── .gitignore                           # Excludes raw data/, models/, *.parquet, *.pkl
└── README.md
