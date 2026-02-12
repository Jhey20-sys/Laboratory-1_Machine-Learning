import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# Load Dataset

wine = load_wine()
X = wine.data
y = wine.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Scale features for Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Train Models

# Logistic Regression
log_model = LogisticRegression(max_iter=5000)
log_model.fit(X_train_scaled, y_train)
y_pred_log = log_model.predict(X_test_scaled)

# Decision Tree
tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train, y_train)
y_pred_tree = tree_model.predict(X_test)

# Accuracy
log_acc = accuracy_score(y_test, y_pred_log)
tree_acc = accuracy_score(y_test, y_pred_tree)

# Classification
log_report = classification_report(y_test, y_pred_log, target_names=wine.target_names)
tree_report = classification_report(y_test, y_pred_tree, target_names=wine.target_names)

# Confusion Matrix
cm_log = confusion_matrix(y_test, y_pred_log)
cm_tree = confusion_matrix(y_test, y_pred_tree)


# Visualizations
# Accuracy Comparison
plt.figure()
plt.bar(['Logistic Regression', 'Decision Tree'],
        [log_acc, tree_acc],
        color=["#518ae4", "#e25605"])
plt.title("Accuracy Comparison (Wine Dataset)")
plt.ylabel("Accuracy")
plt.ylim(0.5, 1.05)
plt.show()

# Confusion Matrices
plt.figure()
plt.imshow(cm_log, cmap='cool')
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.colorbar()
plt.show()

plt.figure()
plt.imshow(cm_tree, cmap='autumn')
plt.title("Confusion Matrix - Decision Tree")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.colorbar()
plt.show()


# Print Metrics & Interpretation

print("=== Logistic Regression ===")
print(f"Accuracy: {log_acc*100:.2f}%")
print("Classification Report:\n", log_report)
print("Confusion Matrix:\n", cm_log)
print("\nInterpretation:")
print("Logistic Regression performs extremely well on the Wine dataset with very high accuracy.")
print("Most predictions are correct, as seen from the confusion matrix.")
print("The precision and recall are nearly perfect for all classes, indicating good generalization.\n")

print("=== Decision Tree ===")
print(f"Accuracy: {tree_acc*100:.2f}%")
print("Classification Report:\n", tree_report)
print("Confusion Matrix:\n", cm_tree)
print("\nInterpretation:")
print("Decision Tree also performs very well, slightly lower accuracy than Logistic Regression.")
print("Minor misclassifications appear between similar classes, as indicated by the confusion matrix.")
print("Precision and recall are still high, showing that the model effectively separates wine classes.")
