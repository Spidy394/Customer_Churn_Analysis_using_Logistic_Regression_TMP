# Project Title

**Customer Churn Analysis Using Logistic Regression**

# Brief Problem Statement

Telecom providers lose revenue when subscribers cancel, and retaining an existing customer is typically cheaper than acquiring a new one. This project builds a **supervised binary classification** pipeline to predict which customers are likely to churn (`Churn = Yes`) from demographics, contract and billing details, and subscribed phone/internet services, and to quantify which factors drive churn risk.

The analysis uses **Logistic Regression** as the primary interpretable model, in three variants:

- **Baseline Logistic Regression**, with default L2 regularization.
- **Class-Weighted Logistic Regression**, which up-weights the minority churn class.
- **Grid-Search-Tuned Logistic Regression**, optimized by 5-fold stratified CV ROC-AUC over `C`, solver, and `class_weight`, interpreted through **coefficients and odds ratios** and tuned with **out-of-fold probability threshold optimization**.

Three benchmark models - **Decision Tree**, **Random Forest**, and **Gradient Boosting** - are trained on the same leak-free `ColumnTransformer`/`Pipeline` preprocessing, and a **VIF multicollinearity check** examines the linear features. Because true churn labels are available, generalization is measured directly on a **stratified 20% held-out test set (1,409 customers)**. The complete analysis, visualizations, comparison, and report are contained in `Customer_Churn_Analysis_Logistic_Regression.ipynb`.

# Summary of Findings

- Three relational CSV files (`churn_data.csv`, `customer_data.csv`, `internet_data.csv`) share an exact 1-to-1 `customerID` match and merge into **7,043 customers and 21 columns**, documented by `Telecom_Churn_Data_Dictionary.csv`.
- The target is moderately imbalanced: **5,174 retained (73.46%)** vs **1,869 churned (26.54%)**, an imbalance ratio of **2.77 : 1**.
- Data quality is high: **0 explicit missing values, 0 duplicate rows, and 0 duplicate `customerID` values**. Converting `TotalCharges` to numeric reveals **11 blank entries**, all with `tenure == 0` and `Churn = No`; these are filled with `0.0`. There are **0 IQR outliers** in `tenure`, `MonthlyCharges`, or `TotalCharges`.
- Churn is heavily concentrated among **new customers** (first 12 months, especially months 1-5) and customers with **higher monthly charges**, often tied to Fiber optic plans.
- The strongest categorical differentiators are **Contract** (Month-to-month ~42.7% vs One year ~11.3% and Two year ~2.8%), **InternetService** (Fiber optic ~41.9% vs DSL ~19.0% and No internet ~7.4%), and **PaymentMethod** (Electronic check ~45.3% vs ~15-17% for automatic payments).
- Among numeric features, `tenure` has the strongest correlation with churn (**r = -0.352**), followed by `MonthlyCharges` (**+0.193**), `TotalCharges` (**-0.198**), and `SeniorCitizen` (**+0.151**).
- Preprocessing drops `customerID`, consolidates `'No internet service'` / `'No phone service'` into `'No'`, fills the 11 blanks, and excludes the engineered `num_services` count because it is the exact linear sum of eight service indicators (perfect multicollinearity). The stratified 80/20 split gives **5,634 train / 1,409 test** rows, both at **26.54%** churn, and produces **23 encoded features**.
- VIF diagnostics flag severe multicollinearity around pricing and service choices: `MonthlyCharges` **861.91**, `InternetService_Fiber optic` **147.79**, `InternetService_No` **103.09**, `PhoneService_Yes` **35.30**, and streaming indicators around **24.0**.
- `GridSearchCV` selects **Logistic Regression with `C=10.0`, `solver='liblinear'`, `class_weight=None`**, achieving **CV ROC-AUC = 0.8464**.
- On the test set at the default `0.50` threshold, **Random Forest (Balanced)** leads on **test ROC-AUC (0.8458)** and **F1 (0.6339)**, **Gradient Boosting** leads on **CV ROC-AUC (0.8487)**, **PR-AUC (0.6618)**, and **precision (0.6644)**, while **Logistic Regression (Baseline)** has the highest **accuracy (0.8055)** and **Decision Tree (Balanced)** the highest **recall (0.8075)**. All six models cluster between **0.8297 and 0.8458** test ROC-AUC.
- Optimizing the tuned Logistic Regression threshold on **out-of-fold training probabilities only** selects **t = 0.335**, raising churn recall from **0.5588 to 0.7193** (+16.05 percentage points) and F1 from **0.6040 to 0.6170**, at the cost of lower precision (**0.6572 to 0.5402**) and accuracy (**0.8055 to 0.7630**).
- The strongest churn risk odds ratio is **`InternetService_Fiber optic` (OR = 7.25)**, while **`InternetService_No` (OR = 0.14)**, **`Contract_Two year` (OR = 0.25)**, and **`tenure` (OR = 0.27)** are the clearest protective factors.

# Detailed Model Findings

## Test-Set Model Comparison

All models use the same preprocessing pipeline and 5-fold stratified CV; test metrics below are at the default threshold `t = 0.50` on **1,409 held-out customers**.

| Model | CV ROC-AUC | Test Accuracy | Precision | Recall | F1-Score | Test ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest (Balanced) | 0.8469 | 0.7566 | 0.5275 | 0.7941 | **0.6339** | **0.8458** | 0.6541 |
| Gradient Boosting | **0.8487** | 0.8020 | **0.6644** | 0.5134 | 0.5792 | 0.8455 | **0.6618** |
| Logistic Regression (Baseline) | 0.8460 | **0.8055** | 0.6582 | 0.5561 | 0.6029 | 0.8422 | 0.6351 |
| Logistic Regression (Balanced) | 0.8459 | 0.7402 | 0.5069 | 0.7861 | 0.6164 | 0.8419 | 0.6341 |
| Logistic Regression (Tuned) | 0.8464 | **0.8055** | 0.6572 | 0.5588 | 0.6040 | 0.8418 | 0.6297 |
| Decision Tree (Balanced) | 0.8250 | 0.7303 | 0.4951 | **0.8075** | 0.6138 | 0.8297 | 0.6008 |

The ranking-based metrics (ROC-AUC and PR-AUC) are nearly identical across the top models, while class weighting and tree ensembles shift the precision/recall balance substantially. Logistic Regression stays competitive on discrimination while providing interpretable coefficients.

## Threshold Optimization (Tuned Logistic Regression)

| Configuration | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tuned LR (`t = 0.500`, default) | **0.8055** | **0.6572** | 0.5588 | 0.6040 | 0.8418 |
| Tuned LR (`t = 0.335`, OOF F1-optimal) | 0.7630 | 0.5402 | **0.7193** | **0.6170** | 0.8418 |

At `t = 0.50`, the tuned model's classification report shows precision **0.85**, recall **0.89**, and F1 **0.87** for non-churners (support 1,035) versus precision **0.66**, recall **0.56**, and F1 **0.60** for churners (support 374). Lowering the threshold to `0.335` catches far more churners for retention outreach while accepting more false positives.

## Churn Risk Drivers and Retention Factors (Tuned Logistic Regression)

| Direction | Feature | Coefficient | Odds Ratio |
| --- | --- | ---: | ---: |
| Increases risk | `InternetService_Fiber optic` | +1.9804 | 7.2456 |
| Increases risk | `StreamingMovies_Yes` | +0.6922 | 1.9981 |
| Increases risk | `StreamingTV_Yes` | +0.6919 | 1.9975 |
| Increases risk | `TotalCharges` (standardized) | +0.5773 | 1.7812 |
| Increases risk | `MultipleLines_Yes` | +0.5218 | 1.6850 |
| Increases risk | `PaymentMethod_Electronic check` | +0.3811 | 1.4640 |
| Increases risk | `PaperlessBilling_Yes` | +0.3697 | 1.4474 |
| Increases risk | `PhoneService_Yes` | +0.3676 | 1.4443 |
| Reduces risk | `InternetService_No` | -2.0002 | 0.1353 |
| Reduces risk | `MonthlyCharges` (standardized) | -1.4345 | 0.2382 |
| Reduces risk | `Contract_Two year` | -1.3695 | 0.2542 |
| Reduces risk | `tenure` (standardized) | -1.2977 | 0.2732 |
| Reduces risk | `Contract_One year` | -0.6990 | 0.4971 |
| Reduces risk | `Dependents_Yes` | -0.2250 | 0.7985 |
| Reduces risk | `OnlineSecurity_Yes` | -0.1906 | 0.8264 |
| Reduces risk | `TechSupport_Yes` | -0.1387 | 0.8705 |

**Multicollinearity note:** `MonthlyCharges` is nearly a linear combination of `InternetService` and add-on services (residual VIF = 861.91). Its multivariate coefficient (`-1.4345`, OR = 0.24) reflects the pricing adjustment *holding service choices constant*, whereas its marginal relationship in EDA is positively associated with churn (r = 0.193). Odds ratios should therefore be treated as conditional associations, not causal effects.

## Validation Note

This is a supervised classification task with labelled churn outcomes, so accuracy, precision, recall, F1, ROC-AUC, and PR-AUC are computed directly on a held-out stratified test set. Leakage is avoided by fitting `StandardScaler` and `OneHotEncoder` inside `Pipeline` objects on training folds only, selecting hyperparameters with 5-fold stratified CV, and choosing the decision threshold on **out-of-fold training probabilities** before evaluating it once on the test set. Limitations include reliance on a single train/test split, high VIF among pricing and service features, a static snapshot without usage or support-ticket history, and an F1 objective that does not reflect the actual cost of retention offers versus lost customers.

# Repository Contents

- `Customer_Churn_Analysis_Logistic_Regression.ipynb` - complete notebook with EDA, leak-free preprocessing, VIF diagnostics, six models, threshold tuning, visualizations, and report. Run with `jupyter notebook Customer_Churn_Analysis_Logistic_Regression.ipynb`.
- `churn_data.csv` - contract, billing, and churn target fields.
- `customer_data.csv` - customer demographics.
- `internet_data.csv` - internet and add-on service subscriptions.
- `Telecom_Churn_Data_Dictionary.csv` - variable names and descriptions.
- `README.md` - project overview and summary of findings.

# Conclusion

This project demonstrates how a leak-free supervised classification pipeline can predict telecom customer churn and surface interpretable retention signals.

The analysis identifies **month-to-month contracts, short tenure, Fiber optic service, and electronic-check billing** as the main risk profiles, while **longer contracts, tenure, and security/support add-ons** are associated with retention. All six tested models achieve similar ranking performance near **0.84-0.85 ROC-AUC**; Logistic Regression is competitive with the tree benchmarks while providing odds ratios that translate directly into business actions, and out-of-fold threshold tuning raises churn recall from **55.88% to 71.93%** when outreach capacity allows.

Overall, the project supports a targeted retention strategy focused on early-tenure, month-to-month, Fiber optic, and electronic-check customers. Future improvements include repeated or nested cross-validation, longitudinal usage and support data, and thresholds calibrated to customer lifetime value and retention-offer cost.
