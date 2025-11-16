import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from xgboost import XGBClassifier
import joblib  

df = pd.read_csv("/home/wala/ml_project/ghazouani-wala_eddine-4ds8-ml_project/water_potability.csv")

num_columns = df.select_dtypes(include=np.number).columns.tolist()
num_columns.remove("Potability")

def prepare_data():
    X = df.drop("Potability", axis=1)
    Y = df["Potability"]

    # IMPUTATION
    imputer = KNNImputer(n_neighbors=5, weights="distance")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    # CLIPPING
    clip_ranges = {}
    for col in num_columns:
        Q1 = X_imputed[col].quantile(0.25)
        Q3 = X_imputed[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        clip_ranges[col] = (lower_bound, upper_bound)

    for col, (min_val, max_val) in clip_ranges.items():
        X_imputed[col] = X_imputed[col].clip(min_val, max_val)

    return X_imputed, Y

def train_model(X, Y):
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    xgb = XGBClassifier(objective='binary:logistic', eval_metric='logloss')
    param_grid = {
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1],
        'n_estimators': [200, 400, 600],
        'subsample': [0.7, 0.8, 1.0],
        'colsample_bytree': [0.7, 0.8, 1.0],
        'min_child_weight': [1, 3, 5]
    }

    grid = GridSearchCV(estimator=xgb, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=2)
    grid.fit(X_train_scaled, y_train)

    print("Best hyperparameters:")
    print(grid.best_params_)

    best_model = grid.best_estimator_

    return best_model, scaler, X_train_scaled, X_test_scaled, y_train, y_test


def evaluate_model(model, X, y, scaler):
    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)

    print("\nAccuracy:", accuracy_score(y, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y, y_pred))
    print("\nClassification Report:\n", classification_report(y, y_pred))

    cm = confusion_matrix(y, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.show()


def save_model(model, scaler, filename):
    joblib.dump({'model': model, 'scaler': scaler}, filename)
    print(f"Model saved to {filename}")

def load_model(filename):
    data = joblib.load(filename)
    print(f"Model loaded from {filename}")
    return data['model'], data['scaler']
