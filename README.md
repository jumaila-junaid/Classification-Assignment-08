# Classification Assignment 08: Chronic Kidney Disease (CKD) prediction

The hospital management wants a model that predicts CKD from a patient's test results. This is a classification problem (CKD = yes or no).

**Dataset:** `CKD.csv`, 399 rows and 25 columns (24 inputs and 1 output, `classification`). No missing values. 249 patients have CKD and 150 do not.

**Pre-processing:**
- Converted the text columns to numbers with `pd.get_dummies(drop_first=True)` (27 input columns, output `classification_yes`).
- Split: `test_size=1/3`, `random_state=0` (266 training rows, 133 test rows), same for all models.
- StandardScaler for models 1 to 5. Not used for Naive Bayes.

## Results (on the 133 test rows)

| Model | Best settings | Accuracy | F1 (weighted) | Recall (CKD) | Missed CKD / False alarms |
| --- | --- | --- | --- | --- | --- |
| 1. Logistic Regression | penalty l2, solver newton-cg | 0.992 | 0.9925 | 0.988 | 1 / 0 |
| 2. SVM | kernel sigmoid, C 10, gamma auto | 0.992 | 0.9925 | 0.988 | 1 / 0 |
| 3. Decision Tree | gini, sqrt, splitter random | 0.985 | 0.9850 | 0.976 | 2 / 0 |
| 4. Random Forest | gini, log2, 100 trees | 0.992 | 0.9925 | 0.988 | 1 / 0 |
| 5. KNN | k = 7 | 0.940 | 0.9405 | 0.902 | 8 / 0 |
| 6. Naive Bayes, Multinomial | default | 0.820 | 0.8216 | 0.720 | 23 / 1 |
| 7. Naive Bayes, Bernoulli | default | 0.940 | 0.9405 | 0.902 | 8 / 0 |
| 8. Naive Bayes, Complement | default | 0.820 | 0.8216 | 0.720 | 23 / 1 |
| 9. Naive Bayes, Gaussian | default | 0.977 | 0.9776 | 0.963 | 3 / 0 |

## Final model

**Logistic Regression** (penalty l2, solver newton-cg): 132 of 133 test rows correct, 1 CKD patient missed, no false alarms. Logistic Regression, SVM and Random Forest tie on the test set, so I chose the simplest one, which is also easy to explain. The full explanation is in the PDF.

## Files

- `1.Logistic_Assi-8.ipynb` to `6.NaiveBayes_Assi-8.ipynb`: one notebook per algorithm
- `CKD_Classification_Assignment_08.pdf`: the document
- `CKD.csv`: the data
- `.sav` files: the saved models and the scaler
