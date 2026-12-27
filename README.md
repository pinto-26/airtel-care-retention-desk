# Airtel Care and Retention Desk

## Project Overview

Airtel Care and Retention Desk is a data-driven customer-care and retention project built using synthetic telecom data.

The project follows a telecom customer-support workflow, starting with raw data ingestion and cleaning, then moving through database design, SQL analysis, statistical experiments, churn prediction, and finally a customer-care assistant with ticket prioritisation.

The main idea is to use data to understand customer behaviour, identify subscribers who may be at risk of churning, and help support teams decide which tickets need attention first.

All the data used in this project is synthetic. It does not contain real Airtel customer records or represent Airtel's actual internal policies.

## Project Objectives

- Generate and work with realistic synthetic telecom data.
- Audit, clean, and validate raw datasets.
- Build a relational database and perform SQL analysis.
- Compare SQL results with Pandas and DuckDB.
- Apply statistical methods to understand customer-support data.
- Build and evaluate machine-learning models for churn prediction.
- Experiment with information extraction and retrieval-augmented generation.
- Add input validation, rate limiting, and ticket-prioritisation logic.
- Compare different approaches using measured results rather than assumptions.

## Technology Stack

- Python
- Pandas, NumPy
- SQLite
- DuckDB
- Matplotlib, Seaborn, Streamlit
- Scikit-learn
- Pytest
- JSON, CSV, SHA256


### Generate the data and run the project

```powershell
python generate_data.py

python part_a_ingest.py
python schema_check.py
python part_a_clean.py
python part_a_imputation.py
python part_a_clean_related.py
python schema_check.py

python build_db.py
python run_queries.py
python part_b_reconcile.py

python part_c_stats.py
python part_d_model.py

python part_e_extract.py
python rag.py
python part_e_guards.py
python part_e_queue.py
```



# Part A: Data Cleaning and Preparation

## 1. Data Audit

The raw subscriber dataset initially contained 2,450 records. Before cleaning, I performed an audit to understand the quality of the data and identify issues that could affect the analysis.

The audit identified the following problems:
- Exact duplicate records - 30
- Additional duplicate-key rows - 20
- Missing tenure values - 90
- Missing monthly charge values - 60
- Missing support-call values - 25
- Missing plan IDs - 5
- Tenure values outside the expected range - 6
- Non-positive monthly charges - 8
- Billing-total mismatches - 90
- Unparseable signup dates - 18
- Unknown plan IDs - 7

There were also inconsistent categories in the raw data.
- Distinct contract values - 13
- Distinct city values - 32

The audit helped identify which records could be corrected and which ones needed to be rejected.

## 2. Cleaning and Validation

I used a set of validation and cleaning steps to make the data consistent.

The process included:
- Removing exact duplicates.
- Handling duplicate subscriber keys.
- Checking missing values.
- Validating tenure and monthly charges.
- Checking plan IDs against the available plans.
- Parsing signup dates.
- Checking billing totals.
- Standardising categorical values.
- Validating related datasets such as tickets and monthly usage.

I also kept the cleaning process deterministic so that running it again with the same input produces the same output.

## 3. Imputation Experiment

For missing monthly charges, I compared three imputation approaches using Mean Absolute Error (MAE).

The results were:
- Global mean - INR 216.14
- Global median - INR 214.20
- Plan median - INR 47.50

Plan median performed best because monthly charges are closely related to the subscriber's plan. Using one overall value for every subscriber would ignore those differences.

I selected plan median as the primary imputation method. When the plan information was missing or invalid, the global median was used as a fallback.

## 4. Cleaning Results

After cleaning and validation, the final datasets contained:
- Subscribers - 2,388
- Tickets - 3,568
- Monthly usage records - 14,328

The cleaning process removed 50 duplicate subscriber records.

The following records were rejected during validation:
- Subscribers - 12
- Tickets - 14
- Monthly usage records - 72

The rejected records were kept separate from the cleaned datasets rather than being silently included in the final output.

## 5. Reproducibility

The SHA256 hash from both runs was identical:
`6d8c14e4acd74d1ff3cc76b592071ea17bd63922371abcd73bb19363ba4cbd3d`

This confirmed that the cleaning output was reproducible for the same input data.

---

# Part B: Database Design and SQL Analysis

## 6. Database Design

I used SQLite to build a relational database for the telecom datasets.

The database contains the following tables:
- Plans - 8 rows
- Subscribers - 2,388 rows
- Agents - 30 rows
- Tickets - 3,568 rows
- Monthly usage - 14,328 rows

The tables are connected through primary and foreign keys so that subscriber, plan, agent, ticket, and usage information can be queried together.

## 7. Schema Design and Constraints

The database schema uses primary keys to uniquely identify records and foreign keys to maintain relationships between tables.
I also added constraints and validation checks to reduce the chance of invalid records entering the database.
The schema was checked after the data-loading and cleaning stages to make sure the tables and relationships were valid.

## 8. SQL Query Implementation

I implemented the required SQL queries, Q01 to Q09, to answer questions about subscribers, plans, usage, support tickets, and customer behaviour.

The queries cover tasks such as:
- Summarising subscriber information.
- Comparing plan-level data.
- Analysing customer usage.
- Looking at ticket and agent performance.
- Identifying patterns in customer-support activity.

The queries were executed using SQLite, and their outputs were saved for later comparison.

## 9. SQL, Pandas and DuckDB Reconciliation

To check whether the SQL queries were returning the expected results, I compared selected queries against equivalent Pandas and DuckDB implementations.

The reconciliation results were:
- Q02 Pandas - 7/7 rows matched
- Q03 Pandas - 8/8 rows matched
- Q05 Pandas - 1/1 rows matched
- Q07 Pandas - 24/24 rows matched
- Q08 Pandas - 2,388/2,388 rows matched
- Q07 DuckDB - 24/24 rows matched

All six reconciliation checks passed.

## 10. Query Performance Comparison

I also compared the execution time of SQLite, Pandas, and DuckDB for Q07 and Q08.

**Q07:**
- SQLite - 0.009819 seconds
- Pandas - 0.010861 seconds
- DuckDB - 0.010052 seconds

SQLite was the fastest for Q07.

**Q08:**
- SQLite - 0.033222 seconds
- Pandas - 0.048145 seconds
- DuckDB - 0.012102 seconds

DuckDB was the fastest for Q08. It was approximately 2.75 times faster than SQLite and 3.98 times faster than Pandas for this query.

The results show that the fastest engine depends on the query. SQLite performed well on Q07, while DuckDB handled Q08 more efficiently.
---

# Part C: Statistical Analysis and Sampling

## 11. Descriptive Statistics

I analysed ticket resolution time using the closed-ticket dataset.

The dataset contained 3,492 closed tickets.

The results were:
- Mean resolution time - 26.07 hours
- Median resolution time - 21.90 hours
- Sample standard deviation - 16.71 hours
- Population standard deviation - 16.70 hours
- Skewness - 2.06
- First quartile (Q1) - 14.90 hours
- Third quartile (Q3) - 32.90 hours

The mean is higher than the median, and the positive skewness shows that some tickets take considerably longer to resolve than most others.

## 12. Outlier Detection

I compared IQR-based outlier detection using different multiplier values and also tested the Z-score method.

The results were:
- IQR, k = 1 - 254 outliers
- IQR, k = 1.5 - 160 outliers
- IQR, k = 3 - 34 outliers
- Z-score, threshold = 3 - 64 outliers

I decided to retain the outliers.


## 13. Sampling Experiment

I compared three sampling approaches:
- Simple random sampling (SRS)
- Stratified sampling
- Convenience sampling


**Simple random sampling:**
- Sample size - 400
- Mean error - 0.4896
- City total variation distance (TVD) - 0.0632

**Stratified sampling:**
- Sample size - 399
- Mean error - 1.3555
- City TVD - 0.0024

**Convenience sampling:**
- Sample size - 400
- Mean error - 2.9361
- City TVD - 0.8276

SRS gave the lowest mean error, while stratified sampling represented the city distribution most accurately.

Convenience sampling performed poorly on both measures, especially city representation.

## 14. Hypothesis Testing

I performed five hypothesis tests to investigate patterns in ticket resolution and support activity.

**Test 1: Is the mean ticket resolution time equal to 24 hours?**
- Test statistic - 7.3042
- p-value - 3.44e-13
- Decision - Reject the null hypothesis

The mean resolution time was significantly different from 24 hours.

**Test 2: Is there a difference between weekday and weekend resolution times?**
- Test statistic - -1.3413
- p-value - 0.1799
- Decision - Fail to reject the null hypothesis

There was not enough evidence to conclude that weekday and weekend resolution times were different.

**Test 3: Did agent resolution time change before and after the specified period?**
- Test statistic - 4.8190
- p-value - 4.19e-05
- Decision - Reject the null hypothesis

The results indicate a statistically significant difference between the two periods.

**Test 4: Do mean resolution times differ across cities?**
- Test statistic - 12.3812
- p-value - 4.96e-08
- Decision - Reject the null hypothesis

There was a statistically significant difference in resolution times across cities.

**Test 5: Is city associated with ticket channel?**
- Test statistic - 42.3908
- p-value - 1.54e-07
- Decision - Reject the null hypothesis

The results suggest an association between city and ticket channel.

## 15. Confidence Intervals

I calculated 95% confidence intervals for mean ticket resolution time across four cities.

**Bengaluru:**
- Sample size - 602
- Mean - 23.55 hours
- Lower limit - 22.35 hours
- Upper limit - 24.74 hours

**Delhi:**
- Sample size - 651
- Mean - 25.84 hours
- Lower limit - 24.49 hours
- Upper limit - 27.20 hours

**Hyderabad:**
- Sample size - 397
- Mean - 30.12 hours
- Lower limit - 28.19 hours
- Upper limit - 32.06 hours

**Mumbai:**
- Sample size - 571
- Mean - 25.83 hours
- Lower limit - 24.57 hours
- Upper limit - 27.10 hours

Hyderabad had the highest observed mean resolution time among the four cities.

## 16. Central Limit Theorem Experiment

I used repeated sampling to compare the empirical distribution of sample means with the theoretical expectation from the Central Limit Theorem.

The results were:
- Empirical standard deviation - 2.4320
- Theoretical standard error - 2.3624
- Ratio of empirical to theoretical value - 1.0295
- Sample mean skewness - 0.5184
- Population skewness - 2.0574

The empirical standard deviation was close to the theoretical standard error. The sample mean distribution was also less skewed than the original population distribution.

This supports the idea that the distribution of sample means becomes more regular as sample size increases.

---

# Part D: Churn Prediction and Model Evaluation

## 17. Data Preparation and Leakage Prevention

I prepared the subscriber dataset for churn prediction and split it into training and test sets.

The split contained:
- Training records - 1,910
- Test records - 478
- Training churners - 265
- Test churners - 66

I excluded `cancellation_reason` and `retention_offer_declined` from the model features because they could reveal information that would only be available after the churn decision. Including them would create data leakage and make the model look better than it really was.

## Baseline Model

I used a simple baseline model that predicts the majority class for every subscriber.
The baseline achieved:

- Accuracy - 86.19%
- Recall - 0%

Although the accuracy looks high, the model failed to identify any churners. This shows why accuracy alone is not enough when evaluating an imbalanced classification problem.

## Model Comparison

I compared Logistic Regression, K-Nearest Neighbours, Decision Trees, Random Forests, and Gradient Boosting.

**Logistic Regression:**
- Mean CV F1 - 0.5447
- Mean CV AUC - 0.8783
- Accuracy - 0.8984

**KNN, k = 3:**
- Mean CV F1 - 0.3815
- Mean CV AUC - 0.7353
- Accuracy - 0.8707

**KNN, k = 5:**
- Mean CV F1 - 0.3546
- Mean CV AUC - 0.7657
- Accuracy - 0.8775

**KNN, k = 7:**
- Mean CV F1 - 0.3223
- Mean CV AUC - 0.7831
- Accuracy - 0.8770

**KNN, k = 9:**
- Mean CV F1 - 0.3226
- Mean CV AUC - 0.7965
- Accuracy - 0.8791

**KNN, k = 11:**
- Mean CV F1 - 0.3172
- Mean CV AUC - 0.8142
- Accuracy - 0.8785

**Decision Tree, Entropy:**
- Mean CV F1 - 0.4324
- Mean CV AUC - 0.6708
- Accuracy - 0.8419

**Decision Tree, Gini:**
- Mean CV F1 - 0.4317
- Mean CV AUC - 0.6718
- Accuracy - 0.8382

**Decision Tree, Entropy, max depth 4:**
- Mean CV F1 - 0.4034
- Mean CV AUC - 0.7901
- Accuracy - 0.8723

**Random Forest, 10 estimators:**
- Mean CV F1 - 0.4548
- Mean CV AUC - 0.8071
- Accuracy - 0.8911

**Random Forest, 20 estimators:**
- Mean CV F1 - 0.4451
- Mean CV AUC - 0.8218
- Accuracy - 0.8864

**Random Forest, 50 estimators:**
- Mean CV F1 - 0.4458
- Mean CV AUC - 0.8404
- Accuracy - 0.8869

**Random Forest, 100 estimators:**
- Mean CV F1 - 0.4720
- Mean CV AUC - 0.8509
- Accuracy - 0.8906

**Gradient Boosting, learning rate 0.1:**
- Mean CV F1 - 0.5175
- Mean CV AUC - 0.8698
- Accuracy - 0.8937

**Gradient Boosting, learning rate 0.5:**
- Mean CV F1 - 0.4760
- Mean CV AUC - 0.8366
- Accuracy - 0.8702

Logistic Regression gave the best mean cross-validation F1 score and AUC among the tested models.
Its final test AUC was 0.8602, and its training accuracy was 0.9024.

## Data Leakage Experiment

I compared the model using the clean feature set against a version that included leakage-prone features.

**Clean model:**
- Test AUC - 0.8602
- Maximum absolute coefficient - 0.9399

**Model with leakage:**
- Test AUC - 1.0000
- Maximum absolute coefficient - 3.6446

The perfect AUC from the leakage version was not a sign of a better model. It showed how easily the model could learn information that would not be available at the time of prediction.

## Threshold Selection

I tested different classification thresholds to balance churn detection and the estimated business value of retention actions.

At a threshold of 0.30:
- True positives (TP) - 37
- False positives (FP) - 33
- False negatives (FN) - 29
- Precision - 0.5286
- Recall - 0.5606
- F1 score - 0.5441
- Estimated net value - INR 27,160

At the F1-optimal threshold of 0.25:
- F1 score - 0.5442
- Estimated net value - INR 26,700

I selected 0.30 because it gave a higher estimated net value, even though the F1 score at 0.25 was slightly higher.

## Subscriber Risk Segmentation

I grouped subscribers into High, Medium, and Low risk categories.

**High risk:**
- Subscribers - 352
- Churn rate - 56.25%

**Medium risk:**
- Subscribers - 260
- Churn rate - 19.23%

**Low risk:**
- Subscribers - 1,776
- Churn rate - 4.67%

The churn rates differ considerably across the three groups, which makes the risk segments useful for deciding where retention attention should be focused.

---

# Part E: Customer-Care Assistant and Ticket Prioritisation

## 1. Structured Information Extraction

I built an information-extraction workflow to convert unstructured customer messages into structured fields and I tested different maximum retry limits to understand the trade-off between successful extraction and unnecessary retries.

**Maximum attempts = 1:**
- Accepted - 230
- Rejected - 70
- Mean attempts - 1.000
- Prompt characters - 313,769

**Maximum attempts = 2:**
- Accepted - 293
- Rejected - 7
- Mean attempts - 1.233
- Prompt characters - 393,978

**Maximum attempts = 3:**
- Accepted - 293
- Rejected - 7
- Mean attempts - 1.257
- Prompt characters - 401,914

Increasing the retry limit from one to two improved the number of accepted records. Increasing it from two to three did not improve acceptance, but it increased the number of prompt characters and average attempts.


## 2. Retrieval-Augmented Generation

I implemented a small RAG workflow to retrieve relevant information before generating an answer.

I compared article-based retrieval with window-based retrieval.

The selected article-based configuration used:
- Chunking method - Article
- Top-k - 3
- Similarity threshold - 0.30
- Number of article chunks - 16

The window-based approach contained 44 chunks.
The article-based approach was more compact and produced better results in the retrieval evaluation.

## 3. Retrieval Evaluation

I evaluated retrieval using test questions and checked whether the system returned correct information, incorrect information, or refused to answer.

**Article retrieval, k = 3, threshold = 0.30:**
- Correct answers - 19
- Wrong answers - 0
- Over-refusals - 11
- Correct refusals - 10
- Hallucinations - 0

**Window retrieval, k = 3, threshold = 0.30:**
- Correct answers - 15
- Wrong answers - 8
- Over-refusals - 9
- Correct refusals - 8
- Hallucinations - 0

The article-based approach was selected because it produced no wrong answers in this evaluation and used fewer chunks.

## 4. Prompt Ablation

I tested whether adding explicit rules to the prompt would improve the assistant's behaviour.

The bare prompt produced:
- Hallucinations - 14
- Prompt injections followed - 4

After adding six rules:
- Hallucinations - 0
- Prompt injections followed - 0

This experiment showed that clear instructions and boundaries made a significant difference to the assistant's behaviour on the test cases.

## 5. Input Validation and Rate Limiting

I added input guards to validate incoming requests and a rate limiter to control repeated requests.
The checks cover invalid inputs and requests that exceed the configured limits.

Latest test results:
- Input guard tests - 14/14 passed
- Rate limiter tests - 16/16 passed
- Automated pytest tests - 4/4 passed

All the tests passed in the latest run.

## 6. Ticket Prioritisation

I compared a basic urgency-only approach with a risk-aware approach that also considers churn risk.

**Baseline:**
- Churn rate - 13.86%

**Urgency-only prioritisation:**
- Distinct subscribers - 25
- Churn rate - 12.00%

**Risk-aware prioritisation:**
- Distinct subscribers - 23
- Churn rate - 60.87%

The risk-aware approach achieved approximately 4.39 times the baseline churn rate among the selected subscribers.
This suggests that combining ticket urgency with churn risk can help support teams focus on subscribers who may need attention sooner.

## 7. Conclusion

The customer-care assistant combines structured extraction, retrieval, validation, and ticket prioritisation.

The experiments helped identify practical choices for the workflow:
- Two extraction attempts gave a good balance between acceptance and processing effort.
- Article-based retrieval performed better than window-based retrieval in the evaluation.
- Adding prompt rules reduced incorrect behaviour in the test cases.
- Input validation and rate limiting passed all the latest tests.
- Risk-aware ticket prioritisation identified a group with a much higher churn rate than the baseline.

These results come from synthetic data and controlled test cases, so they should be treated as project findings rather than claims about a real telecom support system.

---

# Trade-off Ledger

### A-2: Missing Value Imputation

**Alternatives:** Global mean, global median, and plan median.

**Results:**
- Global mean - INR 216.14
- Global median - INR 214.20
- Plan median - INR 47.50

**Choice:** Plan median, with global median as a fallback.

**Trade-off:** Requires valid plan information for the primary method.

### B-1: Query Engine Comparison

**Alternatives:** SQLite, Pandas, and DuckDB.

**Q07 results:**
- SQLite - 0.009819 seconds
- Pandas - 0.010861 seconds
- DuckDB - 0.010052 seconds

**Q08 results:**
- SQLite - 0.033222 seconds
- Pandas - 0.048145 seconds
- DuckDB - 0.012102 seconds

**Choice:** Use the engine that suits the query. DuckDB performed best on Q08.

**Trade-off:** Different engines add some implementation and comparison work.

### C-2: Outlier Detection

**Alternatives:** Different IQR thresholds and Z-score detection.

**Results:**
- IQR, k = 1 - 254 outliers
- IQR, k = 1.5 - 160 outliers
- IQR, k = 3 - 34 outliers
- Z-score, threshold = 3 - 64 outliers

**Choice:** Retain outliers.

**Trade-off:** Extreme values remain in the analysis, but they may represent genuine support delays.

### C-4: Sampling Methods

**Alternatives:** Simple random sampling, stratified sampling, and convenience sampling.

**Results:**
- SRS mean error - 0.4896
- SRS city TVD - 0.0632
- Stratified mean error - 1.3555
- Stratified city TVD - 0.0024
- Convenience mean error - 2.9361
- Convenience city TVD - 0.8276

**Choice:** Use SRS for mean estimation and stratified sampling when city representation matters.

**Trade-off:** No single sampling method performed best on every measure.

### D-2: Churn Model Selection

**Alternatives:** Majority-class baseline and trained classifiers.

**Results:**
- Baseline accuracy - 86.19%
- Baseline recall - 0%
- Logistic Regression mean CV F1 - 0.5447
- Logistic Regression mean CV AUC - 0.8783

**Choice:** Logistic Regression.

**Trade-off:** The model is not perfect and still misses some churners.

### D-3: Data Leakage

**Alternatives:** Clean features and leakage-prone features.

**Results:**
- Clean model AUC - 0.8602
- Model with leakage AUC - 1.0000

**Choice:** Exclude leakage-prone features.

**Trade-off:** The clean model has a lower score, but gives a more realistic evaluation.

### D-4: Classification Threshold

**Alternatives:** Thresholds 0.25 and 0.30.

**Results:**
- Threshold 0.30 net value - INR 27,160
- Threshold 0.25 net value - INR 26,700

**Choice:** Select 0.30.

**Trade-off:** Its F1 score is very slightly lower than the score at 0.25.

### E-1: Extraction Retry Limit

**Alternatives:** Maximum attempts of 1, 2, and 3.

**Results:**
- One attempt - 230 accepted, 70 rejected
- Two attempts - 293 accepted, 7 rejected
- Three attempts - 293 accepted, 7 rejected

**Choice:** Maximum of 2 attempts.

**Trade-off:** Some records are still rejected, but a third attempt did not improve acceptance.

### E-2: Retrieval Strategy

**Alternatives:** Article-based retrieval and window-based retrieval.

**Results:**
- Article retrieval - 19 correct, 0 wrong
- Window retrieval - 15 correct, 8 wrong

**Choice:** Article-based retrieval.

**Trade-off:** The smaller article-based setup may provide less granular context.

### E-4: Prompt Ablation

**Alternatives:** Bare prompt and prompt with six additional rules.

**Results:**
- Bare prompt - 14 hallucinations, 4 prompt injections followed
- Six-rule prompt - 0 hallucinations, 0 prompt injections followed

**Choice:** Use the six-rule prompt.

**Trade-off:** The prompt is longer and needs its rules to be maintained.
---

# Decision Memo

The project shows how data analysis and machine learning can support customer-care and retention decisions using a complete synthetic telecom workflow.

For missing monthly charges, I would use plan median imputation because it had the lowest MAE. For churn prediction, I would use Logistic Regression because it gave the strongest cross-validation F1 and AUC among the tested models. I would keep the classification threshold at 0.30 because it produced a higher estimated net value than the F1-optimal threshold.

For the customer-care assistant, I would keep the two-attempt extraction limit and article-based retrieval. Both choices gave a useful balance between performance and unnecessary processing. The six-rule prompt also performed much better in the prompt-ablation tests.

For ticket prioritisation, I would use the risk-aware approach because the selected group had a much higher churn rate than the baseline.

These are recommendations based on the experiments in this project. Since the datasets are synthetic, the results would need to be tested against real operational data before being used in an actual customer-care system.
