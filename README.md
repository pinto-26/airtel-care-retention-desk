Airtel care and Retension desk

Project Overview
The project is a data driven churn prediction system and customer care assistant .
It aims to identify the subscribers who are more likely to leave(churn) and understand the factors related to it and support customers care team with reliable information.

Project Objectives
1. Ingest and process support tickets
2. Audit the given data
3. Analyse usage pattern
4. Build and evaluate the churn model
5. Knowledge grounded customer care assitant
6. Intergate the components in a interactive application

Technology used
1. Python
2. Pandas
3. Numpy
4. Git


Audit finding
1. Duplicate records
   It could give certain customers influence during model training
2. Missing values
   Reduce the reliabiltiy of the features used for the model
3. Billing inconsistencies
    Distort the relationship between monthly charges and customer charges

Imputation experiment
We compared three strategies for handling the missing monthly charges
1. Global mean
2. Global median
3. Plan median

Selected strategy
Plan median
It produced the lowest Mean Absolute Error(47.50)

Cost of choosing the wrong strategy
Increases the Mean Absolute Error for global mean or global median

When Could Another Strategy Be Better
Global median is prefered when plan information is missing ,unavaialable or unreliable.



Part A: Data Cleaning and Preparation

1. Data Cleaning

The raw datasets were checked for duplicate records, missing values, invalid entries and inconsistencies.

Some of the main cleaning steps included:

Removing exact and duplicate-key records.
Handling missing values.
Checking invalid tenure and monthly charge values.
Validating subscriber and plan IDs.
Checking billing inconsistencies.
 Removing or separating records that could not be reliably cleaned.

### 2. Cleaning Results

Dataset | Original rows | Final rows |
Subscribers | 2,450 | 2,388 |
Support tickets | 3,582 | 3,568 |
Monthly usage | 14,400 | 14,328 |

The cleaning process helped make the datasets more consistent before moving on to database operations and analysis.



## Part B: Database and SQL Analysis

### 1. Database Creation

The cleaned datasets were loaded into an SQLite database.

The database contains the following tables:

- Subscribers
- Plans
- Agents
- Support tickets
- Monthly usage

Primary keys, foreign keys, unique constraints and NOT NULL constraints were used to maintain data consistency.

### 2. SQL Queries

SQL queries were written to explore the data and answer questions related to subscribers, plans, support tickets and usage.

The queries covered:

- Filtering
- Grouping
- Joins
- Set operations
- Ranking
- Feature extraction

A subscriber feature table was also created for the machine learning stage. It contains information such as contract type, tenure, monthly charges, support activity, usage changes and churn status.

### 3. Query Validation

The SQL results were compared with equivalent Pandas and DuckDB results for selected queries.

The outputs matched across the tested queries. This helped check that the queries were producing consistent results.

### 4. Query Performance

SQLite, Pandas and DuckDB were compared using selected analytical queries.

DuckDB performed better on the larger feature extraction query in this small benchmark. It was selected for analytical workloads.

This does not prove that it will always be faster for every dataset or query.

---


## Part C: Statistical Analysis

### 1. Support Ticket Analysis

The cleaned support ticket data was used to study resolution times.

Main results:

- Closed tickets: 3,492
- Mean resolution time: 26.07 hours
- Median resolution time: 21.9 hours
- Standard deviation: 16.71 hours
- Skewness: 2.06

The mean being higher than the median, along with positive skewness, suggests that some tickets take considerably longer to resolve.

### 2. Outlier Analysis

Different methods were used to identify outliers in ticket resolution times.

Results:

- IQR (1.0): 254 outliers
- IQR (1.5): 160 outliers
- IQR (3.0): 34 outliers
- Z-score greater than 3: 64 outliers

The IQR 1.5 method identified 160 outliers. Different methods produced different results because they use different rules to identify unusually high values.

### 3. Sampling Analysis

Simple random sampling, stratified sampling and convenience sampling were compared.

The experiment showed that convenience sampling had the largest error in representing the city distribution. Stratified sampling represented the city distribution more closely, although its estimate of mean resolution time was not the closest in this particular experiment.

### 4. Hypothesis Testing and Confidence Intervals

Hypothesis tests were carried out to examine differences and relationships in the data. These included tests using t-statistics, ANOVA and chi-square.

Confidence intervals were also calculated for ticket resolution times across different cities.

These results helped understand variation in support performance and differences between customer groups.

---

## Part D: Churn Prediction Model

### 1. Data Preparation

The subscriber feature dataset created earlier was used to build the churn prediction model.

The data was split into training and testing sets. Numerical and categorical features were prepared before training.

### 2. Data Leakage Check

A leakage check was performed to identify features that could give the model information it would not normally have when making a prediction.

Two features were identified as potential leakage:

- `retention_offer_declined`
- `cancellation_reason`

Both were excluded from the final model.

Including them produced an AUC of 1.0, which was a sign that the model was using information that would not be available at the intended prediction stage.

### 3. Model Comparison

Different models were tested and compared using cross-validation.

Logistic Regression was selected as the final model.

Results:

- Cross-validation F1: 0.545
- Cross-validation AUC: 0.878
- Cross-validation accuracy: 0.898
- Training accuracy: 0.902
- Test AUC: 0.860

The model was selected based on its overall performance and the need for a model that was easier to interpret.

### 4. Handling Class Imbalance

Three approaches were compared:

- No class balancing
- Class weighting
- SMOTE

Results:

- No balancing: Precision 0.657, Recall 0.348, F1 0.455, AUC 0.860
- Class weighting: Precision 0.373, Recall 0.758, F1 0.500, AUC 0.860
- SMOTE: Precision 0.374, Recall 0.742, F1 0.497, AUC 0.857

Class weighting improved recall compared with the model without balancing, but it also reduced precision.

This shows the trade-off between identifying more potential churners and avoiding unnecessary customer contacts.

### 5. Threshold Selection

The default classification threshold was not used without testing.

Different thresholds were compared using an estimated contact cost of ₹500, a 35% retention success rate and a retained customer value of ₹4,800.

The threshold of 0.30 gave the highest estimated net value in the tested range.

At this threshold:

- True positives: 37
- False positives: 33
- False negatives: 29
- Estimated net value: ₹27,160

These values depend on the assumptions used in the experiment and should not be treated as guaranteed business results.

### 6. Risk Groups

The model's out-of-fold predictions were used to divide subscribers into three risk groups.

- High risk: 352 subscribers, churn rate 56.25%
- Medium risk: 260 subscribers, churn rate 19.23%
- Low risk: 1,776 subscribers, churn rate 4.67%

These groups can help the customer care team decide which subscribers may need attention first.

---

## Part E: Customer Care Assistant and Application

### 1. Support Ticket Extraction

A ticket extraction pipeline was implemented to convert support ticket information into structured data.

The pipeline included:
- Extracting relevant information from support tickets.
- Validating extracted fields against a defined structure.
- Checking whether the output followed the expected format.
- Retrying extraction when necessary.

The extraction process was evaluated using different retry limits. With three attempts:
- Accepted tickets: 293
- Rejected tickets: 7
- Issue-type agreement: 100%

This showed that the extraction pipeline could consistently identify the issue type in the accepted records.

### 2. Knowledge-Based Retrieval

A retrieval system was developed to help the customer care assistant find relevant information from a knowledge base.

Different retrieval settings were compared using the number of retrieved results and similarity thresholds.

The selected configuration used:
- Retrieval strategy: Article-based
- Top-k results: 3
- Similarity threshold: 0.30
- Article hit@1: 70%
- Window hit@1: 73.33%
- Article chunks: 16
- Window chunks: 44

The article-based strategy was selected for the final configuration. The evaluation showed that the retrieval system could find relevant information for most of the tested queries.

### 3. Input Validation and Safety Checks

Input validation checks were added to handle unsuitable or invalid requests.

These included checks for:
- Empty inputs.
- Inputs exceeding the allowed length.
- Repeated characters.
- Prompt injection attempts.
- Requests that try to override the assistant's instructions.

A rate limiter was also implemented to control repeated requests.

Test results:
- Input guard tests: 13 out of 14 passed.
- Rate-limiting tests: 16 out of 16 passed.

The rate limiter passed all its tests. One input guard test still needs investigation.

### 4. Customer Priority Queue

A priority queue was developed to help the customer care team decide which tickets should receive attention first.

Two approaches were compared:

- Urgency-only prioritisation.
- Risk-aware prioritisation using ticket urgency and predicted churn risk.

Results:
- Baseline churn rate: 13.86%
- Urgency-only queue: 25 distinct subscribers, with a churn rate of 12%.
- Risk-aware queue: 23 distinct subscribers, with a churn rate of 60.87%.
- Risk-aware lift over baseline: 4.39 times.

The risk-aware approach identified a group with a higher observed churn rate than the urgency-only approach. This suggests that combining customer risk with ticket urgency can improve prioritisation.

### 5. Interactive Application

A Streamlit application was developed to bring the project components together.

The application provides an interface for working with the customer care and churn analysis workflow.

The application and its chart components were tested using Pytest.
