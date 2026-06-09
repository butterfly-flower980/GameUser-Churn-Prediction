import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("data/game_user_data.csv")

features = [
    "login_days_7d",
    "login_days_30d",
    "avg_session_minutes",
    "total_pay_amount",
    "pay_times",
    "level",
    "battle_times_7d",
    "friend_count",
    "days_since_last_login",
    "task_complete_rate",
]

target = "is_churn"

X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1:", round(f1_score(y_test, y_pred), 4))
print("AUC:", round(roc_auc_score(y_test, y_prob), 4))
print("\n分类报告：")
print(classification_report(y_test, y_pred))

importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\n特征重要性：")
print(importance)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/churn_model.pkl")

importance.to_csv("models/feature_importance.csv", index=False, encoding="utf-8-sig")

print("\n模型已保存：models/churn_model.pkl")