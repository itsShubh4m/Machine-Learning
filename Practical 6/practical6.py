
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load UCI Heart Disease Dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'restecg', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca', 'thal', 'target'
]

df = pd.read_csv(url, names=columns, na_values='?')

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)

# 2. Handle Missing Values
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna(subset=['target'])

for col in df.columns:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

# 3. Convert Target into Binary Classification
# 0 = No Heart Disease
# 1 = Heart Disease

df['target'] = (df['target'] > 0).astype(int)

print("\nMissing Values:")
print(df.isnull().sum())

# 4. Separate Features and Target
X = df.drop('target', axis=1)
y = df['target']

# Convert categorical features into dummy variables
categorical_cols = [
    'sex', 'cp', 'fbs', 'restecg',
    'exang', 'slope', 'ca', 'thal'
]

X = pd.get_dummies(
    X,
    columns=categorical_cols,
    drop_first=True,
    dtype=int
)

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Train Gini and Entropy Models
gini_model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=5,
    random_state=42
)

entropy_model = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=5,
    random_state=42
)

gini_model.fit(X_train, y_train)
entropy_model.fit(X_train, y_train)

# 7. Predictions
gini_pred = gini_model.predict(X_test)
entropy_pred = entropy_model.predict(X_test)

# 8. Compare Model Performance
results = {
    'Gini': {
        'Accuracy': accuracy_score(y_test, gini_pred),
        'Precision': precision_score(y_test, gini_pred, zero_division=0),
        'Recall': recall_score(y_test, gini_pred, zero_division=0),
        'F1 Score': f1_score(y_test, gini_pred, zero_division=0)
    },
    'Entropy': {
        'Accuracy': accuracy_score(y_test, entropy_pred),
        'Precision': precision_score(y_test, entropy_pred, zero_division=0),
        'Recall': recall_score(y_test, entropy_pred, zero_division=0),
        'F1 Score': f1_score(y_test, entropy_pred, zero_division=0)
    }
}

results_df = pd.DataFrame(results).T

print("\nGini vs Entropy Comparison:")
print(results_df.round(3))

print("\nGini Classification Report:")
print(classification_report(y_test, gini_pred, zero_division=0))

print("\nEntropy Classification Report:")
print(classification_report(y_test, entropy_pred, zero_division=0))

# Select Best Model Based on Accuracy
best_name = results_df['Accuracy'].idxmax()

if best_name == 'Gini':
    best_model = gini_model
    best_pred = gini_pred
else:
    best_model = entropy_model
    best_pred = entropy_pred

print("\nBest Model:", best_name)

# GRAPH 1: Heart Disease Distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x='target')

plt.title("Heart Disease Distribution")
plt.xlabel("Heart Disease (0 = No, 1 = Yes)")
plt.ylabel("Number of Patients")
plt.xticks([0, 1], ['No Disease', 'Heart Disease'])

plt.tight_layout()
plt.show()

# GRAPH 2: Correlation Heatmap
plt.figure(figsize=(9, 6))

corr_cols = [
    'age', 'trestbps', 'chol',
    'thalach', 'oldpeak', 'target'
]

sns.heatmap(
    df[corr_cols].corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title("Heart Disease Feature Correlation")
plt.tight_layout()
plt.show()

# GRAPH 3: Gini vs Entropy Accuracy Comparison
plt.figure(figsize=(7, 5))

results_df['Accuracy'].plot(
    kind='bar',
    rot=0
)

plt.title("Gini vs Entropy Accuracy Comparison")
plt.xlabel("Decision Tree Criterion")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.tight_layout()
plt.show()

# GRAPH 4: Feature Importance Comparison
importance = pd.DataFrame({
    'Gini': gini_model.feature_importances_,
    'Entropy': entropy_model.feature_importances_
}, index=X.columns)

importance['Total'] = importance['Gini'] + importance['Entropy']

top_features = importance.nlargest(10, 'Total')

top_features[['Gini', 'Entropy']].plot(
    kind='barh',
    figsize=(9, 6)
)

plt.title("Feature Importance: Gini vs Entropy")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# GRAPH 5: Confusion Matrix of Best Model
cm = confusion_matrix(y_test, best_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['No Disease', 'Heart Disease'],
    yticklabels=['No Disease', 'Heart Disease']
)

plt.title(f"Confusion Matrix - {best_name} Model")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")

plt.tight_layout()
plt.show()

# 9. Display Best Decision Tree
plt.figure(figsize=(20, 10))

plot_tree(
    best_model,
    feature_names=X.columns,
    class_names=['No Disease', 'Heart Disease'],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8
)

plt.title(f"Heart Disease Decision Tree - {best_name}")
plt.tight_layout()
plt.show()
