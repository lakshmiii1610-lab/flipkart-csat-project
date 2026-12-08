# flipkart-csat-project
Customer satisfaction (CSAT) classification project for Flipkart support data.
Notebook: Flipkart_CSAT_Classification_final (2).ipynb

# Flipkart Customer Service Satisfaction (CSAT) Classification

A machine learning project that finds why Flipkart customers are unhappy after a support interaction, and predicts which ones are likely to be unhappy.

## Problem statement
After each support contact, customers rate the service from 1 to 5 (CSAT). This project defines a customer as **dissatisfied when CSAT is 3 or below**, studies what drives dissatisfaction, and builds a model to flag at-risk customers early.

## Dataset
- **85,907** support tickets, 20 columns (28 July to 31 August 2023).
- Channels: Inbound calls, Outbound calls, Email.
- 69% of customers gave a 5. **17.5%** were dissatisfied.

## What I did
1. **EDA:** missing values, duplicates, 19 charts (univariate, bivariate, multivariate), 3 hypothesis tests.
2. **Data cleaning:** dropped a column that was 99.7% empty, flagged 3,128 impossible timestamps, capped and log-transformed price and response time.
3. **Feature engineering:** response time, hour of day, order flags, city grouping, text cleaning for customer remarks.
4. **Modelling:** Logistic Regression, Random Forest and Histogram Gradient Boosting, tuned with RandomizedSearchCV, with class weighting for the imbalance.
5. **Explainability:** permutation importance, and a saved and reloaded model with a sanity check.

## Key findings
- **Response speed matters most:** 11% of customers are unhappy when answered within 5 minutes, and 32% when it takes more than 4 hours.
- **Email** is the weakest channel (26.5% unhappy, against about 17% for calls).
- **Technician visits** (36%) and **seller-cancelled orders** (35%) are about twice the average.
- **Furniture, Mobile and Home Appliances** are the worst product groups (32 to 34%).
- Agents in **on-the-job training** have 20% unhappy customers, against 15 to 17% for other groups.
- All three hypothesis tests (slow response, Email, item price) are statistically significant (p < 0.001).

## Model results (test set, 17,182 tickets)
| Metric | Final model: Random Forest |
|---|---|
| Recall (unhappy customers found) | 0.56 |
| Precision | 0.31 |
| F1 score | 0.40 |
| ROC-AUC | 0.705 |
| PR-AUC | 0.350 (a random guess gives 0.175) |
| Lift in the riskiest 10% of tickets | 2.4x |

A second model that also uses the customer's written remarks reaches PR-AUC of about 0.52. Remarks exist only after the survey, so it suits review, not early warning.

## Recommendations
1. Reply faster: alert at 15 minutes, escalate at 60.
2. Improve email support.
3. Route cancellations, order problems and expensive items to experienced agents, and support trainee agents.
4. Fix root causes such as seller cancellations and technician visits.
5. Use the model's risk score to decide which customers to call back first.

## Files
- `Flipkart_CSAT_Classification_final (2).ipynb`: the full notebook with code, charts, outputs and conclusions.

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy, Scikit-learn.

## Author
Dhanalakshmi K
