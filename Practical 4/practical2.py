
# Practical 4: Decision Tree Classification using Entropy

# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load Iris Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Create DataFrame
df = pd.DataFrame(X, columns=iris.feature_names)
df['Species'] = iris.target_names[y]

print("Iris Dataset:")
print(df.head())

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Decision Tree using Entropy
model = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=3,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# Predict Output
y_pred = model.predict(X_test)

# Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nDecision Tree Accuracy:", accuracy * 100, "%")

# Calculate Root Information Gain
tree = model.tree_

root_feature = tree.feature[0]

left = tree.children_left[0]
right = tree.children_right[0]

root_gain = tree.impurity[0] - (
    tree.weighted_n_node_samples[left] /
    tree.weighted_n_node_samples[0] * tree.impurity[left]
    +
    tree.weighted_n_node_samples[right] /
    tree.weighted_n_node_samples[0] * tree.impurity[right]
)

print("\nRoot Split Feature:",
      iris.feature_names[root_feature])

print("Root Information Gain:", root_gain)

# Print Classification Report
print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=iris.target_names,
    zero_division=0
))

# Plot Decision Tree
plt.figure(figsize=(20, 12))

plot_tree(
    model,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,
    rounded=True,
    fontsize=12,
    precision=2
)

plt.title("Iris Dataset - Decision Tree using Entropy",
          fontsize=18, fontweight='bold')

plt.tight_layout()

# Save high-quality image
plt.savefig("Decision_Tree.png", dpi=300, bbox_inches='tight')


# Class Distribution

plt.figure(figsize=(7, 5))

sns.countplot(
    x='Species',
    data=df,
    hue='Species',
    palette='Set2',
    legend=False
)

plt.title("Iris Flower Class Distribution")
plt.xlabel("Flower Species")
plt.ylabel("Count")
plt.tight_layout()

# Correlation Heatmap

plt.figure(figsize=(8, 6))

sns.heatmap(
    df[iris.feature_names].corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=0.5
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

# Feature Scatter Plot

plt.figure(figsize=(8, 6))

sns.scatterplot(
    x=X[:, 2],
    y=X[:, 3],
    hue=iris.target_names[y],
    palette='Set1',
    s=70
)

plt.title("Petal Length vs Petal Width")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.legend(title="Species")
plt.tight_layout()


# Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

# Feature Importance

importance = model.feature_importances_

plt.figure(figsize=(8, 5))

plt.barh(
    iris.feature_names,
    importance,
    color='teal'
)

plt.title("Decision Tree Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()

# Classification Performance

report = classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names,
    output_dict=True,
    zero_division=0
)

metrics = ['precision', 'recall', 'f1-score']

values = [
    [report[name][m] for m in metrics]
    for name in iris.target_names
]

plt.figure(figsize=(9, 5))

x_pos = np.arange(len(metrics))
width = 0.25

for i, name in enumerate(iris.target_names):
    plt.bar(
        x_pos + i * width,
        values[i],
        width,
        label=name
    )

plt.xticks(x_pos + width, metrics)
plt.ylim(0, 1.1)

plt.title("Classification Performance")
plt.ylabel("Score")
plt.legend()
plt.tight_layout()
plt.show()