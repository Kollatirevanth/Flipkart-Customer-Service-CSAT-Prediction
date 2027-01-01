# Flipkart Customer Service Satisfaction (CSAT) Prediction

An end-to-end Exploratory Data Analysis (EDA), Statistical Hypothesis Testing, NLP, and Machine Learning Classification project predicting **Customer Satisfaction (CSAT)** from **85,907** Flipkart customer support interaction records.

---

## Project Overview

Flipkart handles high volumes of customer support tickets across `Inbound`, `Outcall`, and `Email` channels. This project analyzes operational, agent-level, temporal, and textual factors driving customer satisfaction and builds a deployment-ready classification pipeline to flag **Dissatisfied (`CSAT 1–3`)** vs. **Satisfied (`CSAT 4–5`)** interactions early for proactive service recovery.

* **Project Type:** EDA & Binary Classification (Tabular ML + NLP)
* **Author:** Revanth Siva Sai Kollati
* **GitHub:** [Kollatirevanth](https://github.com/Kollatirevanth)

---

## Dataset Summary

* **File:** `Customer_support_data.csv`
* **Shape:** 85,907 rows × 20 columns (0 duplicate rows)
* **Target Variable (`CSAT Score`):** 5-point ordinal scale mapped to binary `Is_Satisfied`:
  * **Satisfied (`CSAT 4–5`):** 70,836 tickets (**82.5%**)
  * **Dissatisfied (`CSAT 1–3`):** 15,071 tickets (**17.5%**)
* **Key Data Challenges:**
  * High missingness in `connected_handling_time` (99.7%), `Customer_City` (80.1%), `Product_category` (80.0%), `Item_price` (80.0%), `order_date_time` (80.0%), and `Customer Remarks` (66.5%).
  * **3,128 negative response-time anomalies** detected and clipped to `0`.

---

## Key Analytical Insights (EDA & Hypothesis Testing)

### 15 Structured UBM Visualizations
Followed the **Univariate, Bivariate, and Multivariate (UBM)** framework covering:
* CSAT & binary target imbalance
* Channel, category, tenure, shift, and hourly ticket volume distributions
* Response-time skewness (median **5.0 min** vs. mean **136.9 min**)
* Dissatisfaction rates by channel, issue category, tenure, shift, and remark presence
* Channel × Tenure CSAT heatmap, correlation heatmap, and stratified pair plot

### Statistical Hypothesis Testing ($\alpha = 0.05$)
| # | Hypothesis | Test Used | Statistic | P-Value | Result |
|---|---|---|---|---|---|
| 1 | Support channel vs. satisfaction | Chi-Square Test | $\chi^2 = 176.8353$ ($\text{dof}=2$) | `3.99e-39` | Reject $H_0$ — Channel significantly impacts satisfaction |
| 2 | Agent tenure vs. CSAT Score | Kruskal-Wallis H-Test | $H = 223.4554$ | `3.38e-47` | Reject $H_0$ — Tenure significantly affects CSAT |
| 3 | Response time (Dissatisfied > Satisfied) | One-sided Mann-Whitney U | $U = 683,749,954.0$ | `< 0.0001` | Reject $H_0$ — Dissatisfied median RT is **17.0 min** vs. **5.0 min** |

---

## Feature Engineering & Preprocessing

* **Missing Values:** Dropped ultra-sparse `connected_handling_time` and raw ID/timestamp columns; imputed `Product_category`/`Customer_City` with `'Unknown'`; median-imputed `Item_price` with `Has_Item_Price` flag; filled `Customer Remarks` with `''` + `Has_Remark` flag.
* **Outlier Treatment:** Clipped negative response times to `0` and applied 99th-percentile capping (Winsorization) to `Response_Time_Min` and `Item_price`.
* **NLP Pipeline (`Customer Remarks`):** Contraction expansion, lowercasing, punctuation/URL/digit removal, negation-preserving stopword removal, typo correction, tokenization, lemmatization (`WordNetLemmatizer`), POS tagging demo, and **TF-IDF vectorization** (`max_features=1500, ngram_range=(1, 2)`).
* **Transformations & Encoding:** `log1p` transformation on skewed numeric features, `StandardScaler`, and `OneHotEncoder(handle_unknown='ignore', min_frequency=10)` inside a scikit-learn `ColumnTransformer`.
* **Splitting & Imbalance:** **80/20 stratified train-test split** (`random_state=42`) with cost-sensitive class weighting (`class_weight='balanced'`).

---

## Machine Learning Models

Three classification pipelines were trained, evaluated, and tuned using `ROC-AUC`, `Recall (Dissatisfied = 0)`, `Precision (Macro)`, `F1 (Macro)`, and `Accuracy`:

1. **Logistic Regression (`class_weight='balanced'`)** — tuned with `GridSearchCV` + 5-fold `StratifiedKFold`
2. **Random Forest Classifier (`class_weight='balanced_subsample'`)** — tuned with `RandomizedSearchCV`
3. **Gradient Boosting Classifier** — tuned with `RandomizedSearchCV`

**Final Model:** Tuned **Logistic Regression** saved as `flipkart_csat_best_model.joblib` for fast inference, calibrated probabilities, high minority-class recall, and direct coefficient interpretability.

---

## Repository Structure

```text
├── Flipkart_Customer_Service_CSAT_Prediction.ipynb   # Main executed notebook
├── Customer_support_data.csv                         # Dataset (if under 25 MB limit)
├── flipkart_csat_best_model.joblib                   # Serialized best model pipeline
└── README.md                                         # Project documentation
