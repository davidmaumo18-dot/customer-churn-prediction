# Customer Churn Analysis and Prediction

Machine learning internship project at Saiket Systems. The model predicts which telecom customers are likely to churn (leave), so the company can act before they do.

## Dataset
Telco Customer Churn dataset: 7,043 customers, 21 columns, 26.5% churn rate.

## Workflow
1. **Data preparation:** converted `TotalCharges` to numbers (11 blank values filled with 0, since those customers had zero tenure), mapped Yes/No columns to 0/1, one-hot encoded the other categorical columns, and dropped `customerID`.
2. **Train/test split:** 80/20, stratified so churn is 26.5% in both sets.
3. **Feature selection:** ranked features with Random Forest importance and kept the top 15.
4. **Model selection:** compared three models with 5-fold cross-validation (ROC-AUC).
5. **Training:** trained Gradient Boosting on the selected features.
6. **Evaluation:** scored on the held-out test set.

## Model comparison (cross-validation ROC-AUC)
| Model | Score |
|---|---|
| Gradient Boosting | 0.8467 |
| Logistic Regression | 0.8414 |
| Random Forest | 0.8209 |

## Test results
| Metric | Score |
|---|---|
| Accuracy | 0.8041 |
| Precision | 0.6644 |
| Recall | 0.5294 |
| F1-score | 0.5893 |
| ROC-AUC | 0.8413 |

## Key findings
- The most important features were TotalCharges, MonthlyCharges and tenure.
- Only 26% of customers churn, so accuracy alone is misleading. Recall matters most for retention.
- The model caught 198 of 374 churners in the test set.

## Next steps
Lower the decision threshold to catch more churners, and test other models.

## Tools
Python, pandas, scikit-learn, matplotlib, Google Colab.
