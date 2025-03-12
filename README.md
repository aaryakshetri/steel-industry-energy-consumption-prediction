# Steel Industry Energy Consumption Prediction

A machine learning replication and extension study based on the dataset and methodology described in:

> \*\*Sathishkumar V E, Changsun Shin, and Yongyun Cho.\*\*
> \*"Efficient energy consumption prediction model for a data analytic-enabled industry building in a smart city."\*
> Building Research \& Information, Vol. 49, pp. 127–143, 2020.
> DOI: \[10.1080/09613218.2020.1809983](https://doi.org/10.1080/09613218.2020.1809983)

\---

## Overview

This project predicts the energy consumption (`Usage\_kWh`) of a steel manufacturing facility using 15-minute interval sensor readings. The original paper evaluated five models, including Multiple Linear Regression, K-Nearest Neighbors, CART, Support Vector Machine, and Cubist, and concluded that **Cubist yields the best predictive performance**. This study replicates that core finding and extends the comparison to ten models in total, corroborating the paper's conclusion with independent evaluation.

\---

## Dataset

The dataset was sourced from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption) and contains 35,040 records of 15-minute energy readings from a steel plant in South Korea.

|Variable|Type|Description|
|-|-|-|
|`Usage\_kWh`|Target|Industry energy consumption (kWh)|
|`Lagging\_Current\_Reactive\_Power\_kVarh`|Continuous|Lagging reactive power|
|`Leading\_Current\_Reactive\_Power\_kVarh`|Continuous|Leading reactive power|
|`CO2(tCO2)`|Continuous|CO₂ emissions (ppm)|
|`Lagging\_Current\_Power\_Factor`|Continuous|Lagging power factor (%)|
|`Leading\_Current\_Power\_Factor`|Continuous|Leading power factor (%)|
|`NSM`|Integer|Seconds from midnight|
|`WeekStatus`|Categorical|Weekend or Weekday|
|`Day\_of\_week`|Categorical|Day name|
|`Load\_Type`|Categorical|Light / Medium / Maximum Load|

\---

## Key EDA Findings

* `CO2(tCO2)` and `Usage\_kWh` are correlated at **r = 0.99**, making CO₂ a near-perfect proxy for energy use.
* `Lagging\_Current\_Reactive\_Power\_kVarh` is the dominant electrical predictor at **r = 0.90**.
* The hourly profile reveals a classic **two-shift industrial pattern**: near-zero consumption from midnight to 7 AM, a morning peak at \~59 kWh around 9 AM, a midday dip (lunch), a second afternoon peak at 14–16h, then tapering off after 20h.
* Weekday consumption is substantially higher than weekends, and Light Load periods cluster near zero while Maximum Load spans up to \~130 kWh.

\---

## Models Evaluated

Ten regression models were trained on an 80/20 train-test split and evaluated using 5-fold cross-validation.

|#|Model|Shared with Paper|
|-|-|-|
|1|Linear Regression|✅|
|2|ElasticNet|—|
|3|SVR (RBF)|✅|
|4|MLP Regressor|—|
|5|Gradient Boosting|—|
|6|Random Forest|—|
|7|XGBoost|—|
|8|LightGBM|—|
|9|CatBoost|—|
|10|**Cubist**|✅|

\---

## Results

|Rank|Model|CV RMSE μ|CV RMSE σ|Test RMSE|Test MAE|CV %|
|-|-|-|-|-|-|-|
|🥇 1|**Cubist**|0.3696|0.0444|**0.2430**|**0.0467**|**0.87%**|
|2|MLP Regressor|1.0041|0.0338|1.0463|0.5087|3.77%|
|3|LightGBM|1.1299|0.0448|1.0667|0.5399|3.84%|
|4|XGBoost|1.3114|0.0274|1.2571|0.6562|4.52%|
|5|SVR (RBF)|1.3102|0.0747|1.2714|0.5014|4.58%|
|6|Gradient Boosting|1.5308|0.0507|1.5053|0.8036|5.42%|
|7|CatBoost|—|—|2.0817|1.2641|7.49%|
|8|Random Forest|2.3107|0.0514|2.1530|1.1295|7.75%|
|9|Linear Regression|4.7720|0.1776|4.2232|2.5799|15.20%|
|10|ElasticNet|5.1507|0.1087|4.8506|3.2645|17.45%|

> \*\*CV %\*\* = Coefficient of Variation = (RMSE / mean(y)) × 100. Values below 10% indicate excellent fit.

\---

## Conclusion

Our independent evaluation **fully corroborates the central finding of Sathishkumar et al. (2020)**. Cubist achieved a Test RMSE of **0.243 kWh** and a CV% of **0.87%** , outperforming every other model across all metrics by a wide margin, including seven models not present in the original paper. This consistency strongly validates the authors' conclusion that Cubist's rule-based piecewise linear structure is particularly well-suited to industrial energy data, where consumption is governed by discrete operational regimes (shift schedules, load states, on/off periods) rather than smooth continuous relationships.

Linear models (Linear Regression, ElasticNet) performed poorly with CV% above 15%, confirming the inherently nonlinear nature of the target variable — also consistent with the original paper's findings.

\---

## Metrics Guide

|CV % Range|Interpretation|
|-|-|
|< 10%|✅ Excellent fit|
|10–20%|⚠️ Acceptable|
|> 20%|❌ Poor — revisit features or model|

\---

## Requirements

```
pandas numpy matplotlib seaborn scikit-learn
xgboost lightgbm catboost cubist
```

Install all dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm catboost cubist
```

\---

## Usage

```bash
# 1. Clone or download the project
# 2. Place your dataset CSV in the project folder
# 3. Update CSV\_PATH in energy\_prediction.py
# 4. Run
python energy\_prediction.py
```

Output files generated: `eda\_distributions.png`, `eda\_correlation.png`, `eda\_categorical.png`, `eda\_hourly\_profile.png`, `model\_comparison\_bars.png`, `model\_cv\_errorbars.png`, `model\_actual\_vs\_pred.png`, `model\_feature\_importance.png`, `model\_leaderboard\_heatmap.png`, `model\_results.csv`.

