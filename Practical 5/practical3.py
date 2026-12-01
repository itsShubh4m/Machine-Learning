
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)
from sklearn.preprocessing import LabelEncoder

# 1. Load Titanic Dataset
url = "https://raw.githubusercontent.com/datasciencedummy/datasets/main/titanic.csv"

try:
    df = pd.read_csv(url)
except:
    import seaborn as sns
    df = sns.load_dataset("titanic")

print("First 5 rows:")
print(df.head())

# 2. Select Important Features
df = df[['survived', 'pclass', 'sex', 'age',
         'sibsp', 'parch', 'fare', 'embarked']]

# Convert categorical columns
df['sex'] = df['sex'].map({'male': 0, 'female': 1})

df['embarked'] = df['embarked'].map({
    'S': 0, 'C': 1, 'Q': 2
})

# 3. Handle Missing Values
df['age'] = df['age'].fillna(df['age'].median())
df['fare'] = df['fare'].fillna(df['fare'].median())
df['embarked'] = df['embarked'].fillna(
    df['embarked'].mode()[0]
)

print("\nMissing Values:")
print(df.isnull().sum())

# 4. Separate Features and Target
X = df.drop('survived', axis=1)
y = df['survived']

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Train Decision Tree Model
model = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# 7. Prediction
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# GRAPH 1: Survival Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x='survived')
plt.title("Titanic Survival Distribution")
plt.xlabel("Survival (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.xticks([0, 1], ['Not Survived', 'Survived'])
plt.tight_layout()

# GRAPH 2: Age Distribution by Survival
plt.figure(figsize=(8, 5))
sns.histplot(
    data=df, x='age', hue='survived',
    bins=25, kde=True, multiple='stack'
)
plt.title("Age Distribution by Survival")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.tight_layout()

# GRAPH 3: Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values()

plt.figure(figsize=(8, 5))
importance.plot(kind='barh')
plt.title("Decision Tree Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()

# GRAPH 4: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=['Not Survived', 'Survived'],
    yticklabels=['Not Survived', 'Survived']
)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Survival")
plt.ylabel("Actual Survival")
plt.tight_layout()

# GRAPH 5: ROC Curve
y_prob = model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))
plt.plot(
    fpr, tpr,
    label=f'ROC Curve (AUC = {roc_auc:.2f})'
)
plt.plot([0, 1], [0, 1], linestyle='--')
plt.title("ROC Curve - Titanic Survival Prediction")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid()
plt.tight_layout()

# 8. Display Decision Tree
plt.figure(figsize=(20, 10))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=['Not Survived', 'Survived'],
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title("Decision Tree for Titanic Survival Prediction")
plt.tight_layout()
plt.show()

