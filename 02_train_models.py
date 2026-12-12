import os
import time
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data_clean/dataset_longsor_kendari.csv")

features = ["slope_rank", "slope_pct", "curah_hujan_mm", "tutupan_lahan_kode"]
X = df[features]
y = df["kelas_peringatan"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 1. Model Decision Tree
t0 = time.time()
dt_model = DecisionTreeClassifier(criterion="gini", max_depth=8, random_state=42)
dt_model.fit(X_train, y_train)
dt_train_time = time.time() - t0
y_pred_dt = dt_model.predict(X_test)

# 2. Model AdaBoost (menggunakan Decision Tree sebagai base estimator)
t0 = time.time()
ab_model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=4, random_state=42),
    n_estimators=100,
    learning_rate=0.8,
    random_state=42
)
ab_model.fit(X_train, y_train)
ab_train_time = time.time() - t0
y_pred_ab = ab_model.predict(X_test)

def get_metrics(name, y_true, y_pred, train_time):
    return {
        "Model": name,
        "Akurasi (%)": round(accuracy_score(y_true, y_pred) * 100, 2),
        "Presisi (%)": round(precision_score(y_true, y_pred, average="weighted") * 100, 2),
        "Recall (%)": round(recall_score(y_true, y_pred, average="weighted") * 100, 2),
        "F1-Score (%)": round(f1_score(y_true, y_pred, average="weighted") * 100, 2),
        "Waktu Latih (detik)": round(train_time, 4)
    }

results_df = pd.DataFrame([
    get_metrics("Decision Tree", y_test, y_pred_dt, dt_train_time),
    get_metrics("AdaBoost", y_test, y_pred_ab, ab_train_time)
])

results_df.to_csv("models/perbandingan_model.csv", index=False)
joblib.dump(dt_model, "models/decision_tree_longsor.joblib")
joblib.dump(ab_model, "models/adaboost_longsor.joblib")

print("=== HASIL EVALUASI MODEL (DATA UJI 20%) ===")
print(results_df.to_string(index=False))
print("\nDetail Classification Report AdaBoost:")
print(classification_report(y_test, y_pred_ab, target_names=["Aman", "Waspada", "Siaga", "Awas"]))