import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score , classification_report

# Loading the dataset
df = pd.read_csv("data/training_dataset.csv")
# Re-mapping the label as 0 declined, 2=1=improved
df["label"] = df["label"].map({
    0:0,
    2:1
})
# Separating Features & Target
X = df.drop(columns=["label"])
y = df["label"]

# Applying Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.42, random_state=42, stratify=y)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Training Logistic Regression
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Predict
y_pred = model.predict(X_test_scaled)

# Evaluation
lr_acc = accuracy_score(y_pred, y_test)
print("LogisticRegression Accuracy Score: ",lr_acc)

print("LogisticRegression Classification Report",classification_report(y_test, y_pred))

# Training RandomForest Classifier
rf_model = RandomForestClassifier(
    n_estimators = 100,
    random_state = 42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_acc = accuracy_score(y_test,rf_pred)
print("Random Forest Accuracy: ",rf_acc)
print("Random Forest Classification Report", classification_report(y_test, y_pred))

# Training XGboost
xgb_model = XGBClassifier(
    eval_metric = "mlogloss",
    random_state = 42
)

xgb_model.fit(X_train, y_train)

xgb_pred = xgb_model.predict(X_test)

# Evaluate
xgb_acc = accuracy_score(y_test, xgb_pred)
print("XGB Accuracy: ", xgb_acc)

# Comparison Table

results = {
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ],
    "Accuracy": [
        lr_acc,
        rf_acc,
        xgb_acc
    ]
}

comparison_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(comparison_df)