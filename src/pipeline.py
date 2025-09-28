# file: pipeline.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.inspection import permutation_importance
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- 1. Load dataset ---
df = pd.read_csv("data/student-mat.csv", sep=';')  # UCI dataset uses ';' separator
df['pass'] = (df['G3'] >= 10).astype(int)  # create binary target (1=pass)

print("Dataset shape:", df.shape)
print(df['pass'].value_counts())

# --- 2. Split features/target ---
X = df.drop(columns=['G1','G2','G3','pass'])  # drop intermediate grades to avoid leakage
y = df['pass']

# detect numeric and categorical columns
num_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object']).columns.tolist()
print("Numeric features:", num_cols)
print("Categorical features:", cat_cols)

# --- 3. Preprocessing ---
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, num_cols),
    ('cat', categorical_transformer, cat_cols)
])

# --- 4. Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# --- 5. Logistic Regression baseline ---
pipe_lr = Pipeline(steps=[
    ('preproc', preprocessor),
    ('clf', LogisticRegression(max_iter=1000))
])
pipe_lr.fit(X_train, y_train)
y_pred_lr = pipe_lr.predict(X_test)
print("\n=== Logistic Regression Report ===")
print(classification_report(y_test, y_pred_lr))
print("LogReg ROC-AUC:", roc_auc_score(y_test, pipe_lr.predict_proba(X_test)[:,1]))

# --- 6. Random Forest model ---
pipe_rf = Pipeline(steps=[
    ('preproc', preprocessor),
    ('clf', RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42))
])
pipe_rf.fit(X_train, y_train)
y_pred_rf = pipe_rf.predict(X_test)
print("\n=== Random Forest Report ===")
print(classification_report(y_test, y_pred_rf))
print("RF ROC-AUC:", roc_auc_score(y_test, pipe_rf.predict_proba(X_test)[:,1]))

# --- 7. Confusion matrix plot ---
cm = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(4,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion matrix (RF)")
plt.tight_layout()
plt.savefig("fig_confusion_matrix.png", bbox_inches='tight')
print("Saved: fig_confusion_matrix.png")

# --- 8. Feature importance (robust version) ---
preproc = pipe_rf.named_steps['preproc']
clf = pipe_rf.named_steps['clf']

# transform test set
X_test_trans = preproc.transform(X_test)

# get feature names robustly
try:
    feature_names = preproc.get_feature_names_out()
except Exception:
    try:
        ohe = preproc.named_transformers_['cat'].named_steps['onehot']
        try:
            ohe_names = ohe.get_feature_names_out(cat_cols)
        except Exception:
            ohe_names = ohe.get_feature_names(cat_cols)
    except Exception:
        ohe_names = []
    feature_names = np.concatenate([num_cols, ohe_names])

# compute permutation importance
result = permutation_importance(clf, X_test_trans, y_test, n_repeats=10, random_state=42, n_jobs=-1)
importances = result.importances_mean
if len(importances) != len(feature_names):
    minlen = min(len(importances), len(feature_names))
    feature_names = feature_names[:minlen]
    importances = importances[:minlen]

imp_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
imp_df = imp_df.sort_values('importance', ascending=False).head(20)

plt.figure(figsize=(6, max(4, 0.25*len(imp_df))))
sns.barplot(data=imp_df, x='importance', y='feature')
plt.title("Top permutation importances")
plt.tight_layout()
plt.savefig("fig_feature_importance.png", bbox_inches='tight')
print("Saved: fig_feature_importance.png")

# --- 9. Save model ---
os.makedirs("models", exist_ok=True)
joblib.dump(pipe_rf, "models/best_rf.joblib")
print("Saved model: models/best_rf.joblib")
