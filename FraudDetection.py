# ==========================================
# 1. Import Libraries
# ==========================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression

from imblearn.over_sampling import SMOTE

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

import matplotlib.pyplot as plt


# ==========================================
# 2. Load Dataset
# ==========================================

df = pd.read_csv(r"C:\FraudDetection\synthetic_fraud_dataset.csv")

print("Dataset Shape:", df.shape)
print(df.head())


# ==========================================
# 3. Timestamp Processing
# ==========================================

df['Timestamp'] = pd.to_datetime(df['Timestamp'])

df['hour'] = df['Timestamp'].dt.hour
df['day'] = df['Timestamp'].dt.day
df['weekday'] = df['Timestamp'].dt.weekday


# ==========================================
# 4. Fraud Feature Engineering
# ==========================================

df = df.sort_values(['User_ID','Timestamp'])


# Time difference between transactions
df['time_diff'] = df.groupby('User_ID')['Timestamp'].diff().dt.total_seconds()
df['time_diff'] = df['time_diff'].fillna(0)


# Rapid transactions
df['rapid_transaction'] = (df['time_diff'] < 60).astype(int)


# User transaction frequency
df['user_transaction_count'] = df.groupby('User_ID')['User_ID'].transform('count')


# Daily transaction spike
df['user_daily_txn'] = df.groupby(['User_ID','day'])['User_ID'].transform('count')


# Average transaction amount
df['user_avg_amount'] = df.groupby('User_ID')['Transaction_Amount'].transform('mean')


# Deviation from normal spending
df['amount_deviation'] = abs(df['Transaction_Amount'] - df['user_avg_amount'])


# Distance anomaly
df['distance_risk'] = (
    df['Transaction_Distance'] > df['Transaction_Distance'].median()
).astype(int)


# Night transaction detection
df['night_transaction'] = (
    (df['hour'] >= 0) & (df['hour'] <= 5)
).astype(int)


# Device switching
df['device_switch'] = (
    df.groupby('User_ID')['Device_Type']
    .transform(lambda x: x != x.shift())
).astype(int)


# Merchant fraud risk
merchant_fraud_rate = df.groupby('Merchant_Category')['Fraud_Label'].mean()
df['merchant_risk'] = df['Merchant_Category'].map(merchant_fraud_rate)


# Spending ratio (behavior anomaly)
df['spending_ratio'] = df['Transaction_Amount'] / (df['user_avg_amount'] + 1)


# Transaction velocity
df['amount_velocity'] = df.groupby('User_ID')['Transaction_Amount']\
                          .rolling(3).sum().reset_index(0, drop=True)


# ==========================================
# 5. Drop Unnecessary Columns
# ==========================================

df = df.drop(['Transaction_ID','Timestamp','Risk_Score'], axis=1)


# ==========================================
# 6. Encode Categorical Variables
# ==========================================

cat_cols = df.select_dtypes(include='object').columns

for col in cat_cols:
    
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])


# ==========================================
# 7. Fix Missing / Infinite Values
# ==========================================

df = df.replace([np.inf, -np.inf], np.nan)
df = df.fillna(df.median(numeric_only=True))

print("Remaining Missing Values:", df.isna().sum().sum())


# ==========================================
# 8. Define Features & Target
# ==========================================

X = df.drop(['Fraud_Label','User_ID'], axis=1)

y = df['Fraud_Label']


# ==========================================
# 9. Train Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


# Safety check
print("NaN in X_train:", X_train.isna().sum().sum())


# ==========================================
# 10. Handle Imbalanced Data
# ==========================================

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print("After SMOTE:", np.bincount(y_train_smote))


# ==========================================
# 11. Define Models
# ==========================================

lgb_model = LGBMClassifier(
    
    n_estimators=600,
    learning_rate=0.03,
    max_depth=10,
    num_leaves=60,
    subsample=0.8,
    colsample_bytree=0.8
)

xgb_model = XGBClassifier(
    
    n_estimators=600,
    learning_rate=0.03,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss'
)

rf_model = RandomForestClassifier(
    
    n_estimators=350,
    max_depth=14,
    n_jobs=-1
)


# ==========================================
# 12. Stacking Ensemble Model
# ==========================================

stack_model = StackingClassifier(
    
    estimators=[
        ('lgb', lgb_model),
        ('xgb', xgb_model),
        ('rf', rf_model)
    ],
    
    final_estimator=LogisticRegression(),
    
    passthrough=True
)


# ==========================================
# 13. Cross Validation
# ==========================================

kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_scores = cross_val_score(
    
    stack_model,
    X_train_smote,
    y_train_smote,
    cv=kfold,
    scoring='roc_auc'
)

print("\nCross Validation ROC-AUC:", cv_scores)
print("Average CV Score:", cv_scores.mean())


# ==========================================
# 14. Train Final Model
# ==========================================

stack_model.fit(X_train_smote, y_train_smote)


# ==========================================
# 15. Predictions
# ==========================================

y_pred = stack_model.predict(X_test)

y_prob = stack_model.predict_proba(X_test)[:,1]


# ==========================================
# 16. Evaluation
# ==========================================

print("\nClassification Report\n")

print(classification_report(y_test, y_pred))

roc = roc_auc_score(y_test, y_prob)

print("ROC-AUC Score:", roc)


# ==========================================
# 17. Feature Importance (LightGBM)
# ==========================================

# lgb_model.fit(X_train_smote, y_train_smote)

# importances = lgb_model.feature_importances_

# feat_importance = pd.Series(importances, index=X.columns)

# feat_importance.sort_values().tail(10).plot(kind='barh')

# plt.title("Top Fraud Detection Features")

# plt.show()