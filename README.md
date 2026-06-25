# 📦 Predict Future Sales — Retail Demand Forecasting

> **Type:** Time-Series Forecasting · Model Comparison · Hyperparameter Tuning
>
> **Tools:** Python · Pandas · Scikit-learn · NumPy
>
> **Dataset:** [Competitive Data Science: Predict Future Sales](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales) — Kaggle Competition

---

## 🏢 Business Problem

A large Russian software retailer (**1C Company**) operates **60 shops** selling **22,000+ items**. Inaccurate monthly forecasts cause:
- **Overstock** on slow-moving items → wasted inventory cost
- **Stockouts** on fast movers → lost revenue and poor customer experience

**Goal:** Predict `item_cnt_month` — next month's sales per shop-item combination.

---

## 📐 Approach

| Step | What I Did |
|------|-----------|
| **Data Prep** | Merged sales transactions with shop & item category metadata; converted daily dates to monthly (`YYYY-MM`) |
| **Feature Engineering** | Aggregated `item_cnt_day` by `date + shop_id + item_id`; pivoted into time-series matrix (shop × item × month); merged with test set via left join |
| **Model Benchmarking** | Trained 6 models on identical train/test split and compared test MSE |
| **Hyperparameter Tuning** | Applied `RandomizedSearchCV` (5-fold CV) on GBM — tuned learning rate, max depth, n_estimators, min_samples_split, min_samples_leaf |
| **Final Prediction** | Best model used to predict `item_cnt_month` on test set; submitted to Kaggle |

---

## 🤖 Models Compared

| Model | Notes |
|-------|-------|
| Linear Regression | Baseline |
| Ridge Regression | L2 regularisation |
| Lasso Regression | L1 regularisation |
| Random Forest (100 trees) | Non-linear, handles interactions |
| Voting Regressor | Ensemble of all above |
| **Gradient Boosting ✅** | **Best — tuned with RandomizedSearchCV** |

---

## 📊 Key Findings

- **Tuned GBM** achieved the lowest test MSE — significantly outperformed linear baselines
- **Voting Regressor** was stable but didn't beat tuned GBM
- Linear models underperformed due to non-linear shop × item × time interactions
- Hyperparameter tuning impact: **learning rate** and **max depth** had the highest influence on GBM performance

---

## 💡 Business Recommendation

> Deploy tuned GBM as the monthly forecasting engine. Retrain each month with fresh sales data — retail demand shifts with seasons and promotions. Next iteration: add promotion flags and holiday indicators as features.

---

## 📁 Repository Structure

```
predict-future-sales/
│
├── notebook/
│   └── predict-future-sale.ipynb
│
├── output/
│   └── prediction.csv            ← Kaggle submission file
│
└── README.md
```

---

## 🚀 How to Run

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/predict-future-sales.git

# Install dependencies
pip install pandas numpy scikit-learn

# Run the notebook
jupyter notebook notebook/predict-future-sale.ipynb
```

> 📎 Competition: [Predict Future Sales on Kaggle](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales)
