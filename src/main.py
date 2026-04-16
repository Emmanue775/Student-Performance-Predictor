# =========================
# 1. Import Libraries
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================
# 2. Create Dataset
# =========================
np.random.seed(42)
n = 500

data = pd.DataFrame({
    'study_hours': np.random.uniform(1, 10, n),
    'attendance': np.random.uniform(50, 100, n),
    'parent_education': np.random.choice(['high_school', 'bachelor', 'master'], n),
    'family_income': np.random.choice(['low', 'medium', 'high'], n),
    'internet_access': np.random.choice(['yes', 'no'], n),
    'previous_score': np.random.uniform(40, 90, n)
})

# Target Variable
data['final_score'] = (
    5 * data['study_hours'] +
    0.3 * data['attendance'] +
    0.5 * data['previous_score'] +
    np.random.normal(0, 5, n)
)

# =========================
# 3. Feature Engineering
# =========================
data['study_efficiency'] = data['previous_score'] / data['study_hours']
data['attendance_study_interaction'] = data['attendance'] * data['study_hours']

# =========================
# 4. EDA (Optional but useful)
# =========================
print("\nDataset Preview:\n", data.head())

sns.histplot(data['final_score'], kde=True)
plt.title("Final Score Distribution")
plt.show()

sns.heatmap(data.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# =========================
# 5. Split Data
# =========================
X = data.drop('final_score', axis=1)
y = data['final_score']

num_features = [
    'study_hours', 'attendance', 'previous_score',
    'study_efficiency', 'attendance_study_interaction'
]

cat_features = [
    'parent_education', 'family_income', 'internet_access'
]

# =========================
# 6. Preprocessing Pipeline
# =========================
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_features),
    ('cat', OneHotEncoder(drop='first'), cat_features)
])

# =========================
# 7. Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 8. Model Comparison
# =========================
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(),
    "Decision Tree": DecisionTreeRegressor()
}

print("\nModel Comparison:")

for name, model in models.items():
    pipe = Pipeline([
        ('preprocessing', preprocessor),
        ('model', model)
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    print(f"{name}:")
    print("  MAE:", mean_absolute_error(y_test, y_pred))
    print("  R2 :", r2_score(y_test, y_pred))
    print()

# =========================
# 9. Final Model (Ridge + GridSearch)
# =========================
pipeline = Pipeline([
    ('preprocessing', preprocessor),
    ('model', Ridge())
])

param_grid = {
    'model__alpha': [0.1, 1.0, 10.0]
}

grid = GridSearchCV(pipeline, param_grid, cv=5)
grid.fit(X_train, y_train)

print("\nBest Parameters:", grid.best_params_)

# =========================
# 10. Final Evaluation
# =========================
y_pred = grid.predict(X_test)

print("\nFinal Model Performance:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 :", r2_score(y_test, y_pred))

# =========================
# 11. Feature Importance
# =========================
model = grid.best_estimator_.named_steps['model']

feature_names = num_features + list(
    grid.best_estimator_.named_steps['preprocessing']
    .transformers_[1][1]
    .get_feature_names_out(cat_features)
)

importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': model.coef_
}).sort_values(by='Importance', ascending=False)

print("\nFeature Importance:\n", importance)

# =========================
# 12. Sample Prediction
# =========================
sample = pd.DataFrame({
    'study_hours': [5],
    'attendance': [80],
    'parent_education': ['bachelor'],
    'family_income': ['medium'],
    'internet_access': ['yes'],
    'previous_score': [70],
    'study_efficiency': [70/5],
    'attendance_study_interaction': [80*5]
})

prediction = grid.predict(sample)
print("\nSample Predicted Score:", prediction[0])

# =========================
# 13. Save Model (FINAL STEP)
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'student_model.pkl')

# Ensure model directory exists
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

joblib.dump(grid.best_estimator_, MODEL_PATH)

print("\n✅ Model saved at:", MODEL_PATH)