# Dibeties-detection-model---Machine-Learning
this is a machine learning project where I have trained the model with multiple algorithm like Logistical regrassion , random forest , gradiant boosting. but I analysis that linear regression worked fine. so exported the model of liner regrassion.

# Diabetes Prediction using Machine Learning

A beginner project that predicts whether a person has diabetes (yes or no) from health measurements. I built it to learn the basic machine learning workflow.

## Dataset
Pima Indians Diabetes dataset (`dataset_37.arff`): 768 records, 8 features and 1 target.

- **Features:** pregnancies, glucose, blood pressure, skin thickness, insulin, BMI, diabetes pedigree, age
- **Target:** 1 = diabetes (268 rows), 0 = no diabetes (500 rows)

## What I did
1. Loaded the ARFF file and renamed the columns
2. Converted the labels to 1 and 0
3. Treated impossible zeros (such as BMI = 0) as missing and filled them with the median
4. Split the data into training and test sets
5. Scaled the features for Logistic Regression
6. Compared three models and saved the chosen one with `joblib`

## Results (154 test rows, diabetes class)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (balanced) | 0.70 | 0.56 | **0.73** | 0.63 |
| Random Forest | 0.72 | 0.61 | 0.62 | 0.61 |
| Gradient Boosting | 0.75 | 0.66 | 0.64 | 0.65 |

I chose **Logistic Regression** because it found the most diabetes cases (highest recall) and is easy to explain. It does raise more false alarms.

## How to run
```bash
pip install pandas numpy scipy scikit-learn joblib matplotlib
python train.py
```

## What I learned
- Check that class labels are mapped the right way round
- Accuracy alone can be misleading with imbalanced data
- Missing values can be hidden as zeros
- Scaling helps Logistic Regression converge

## Limitations
- The data is small
- I compared models on the test set, so the scores may be a little optimistic
- This is a learning project and **not for medical use**

