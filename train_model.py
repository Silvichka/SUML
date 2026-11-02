import os

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

print("Step 1: Load and explore the dataset")

iris = load_iris()

X = iris.data
y = iris.target

class_names = iris.target_names

print(f"Number of samples:  {X.shape[0]}")
print(f"Number of features: {X.shape[1]}")
print(f"Feature names:      {list(iris.feature_names)}")
print(f"Class names:        {class_names.tolist()}")
print(f"Example - first flower: features = {X[0]}, label = {y[0]} ({class_names[y[0]]})")
print()

print("Step 2: Split into training and test sets")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Test samples:     {len(X_test)}")
print()


print("Step 3: Train a classifier")

model = LogisticRegression(max_iter=200)

model.fit(X_train, y_train)

print("Model trained.")
print(f"Learned coefficients shape: {model.coef_.shape} (3 classes x 4 features)")
print(f"Learned intercepts shape:   {model.intercept_.shape} (one per class)")
print()

print("Step 4: Make predictions on the test set")

y_pred = model.predict(X_test)

print("First 10 test samples:")
print(f"{'#':>3}  {'Actual':<12} {'Predicted':<12} Result")
for i in range(10):
    actual_name = class_names[y_test[i]]
    predicted_name = class_names[y_pred[i]]
    result = "correct" if y_test[i] == y_pred[i] else "INCORRECT"
    print(f"{i + 1:>3}  {actual_name:<12} {predicted_name:<12} {result}")
print()

print("Step 5: Evaluate the model")

accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print()

cm = confusion_matrix(y_test, y_pred)

print("Confusion matrix (rows = actual, columns = predicted):")
print(f"{'':<12}" + "".join(f"{name:>12}" for name in class_names))
for i, name in enumerate(class_names):
    print(f"{name:<12}" + "".join(f"{count:>12}" for count in cm[i]))
print()

correct = cm.trace()
incorrect = cm.sum() - correct
print(f"Correctly classified:   {correct}")
print(f"Incorrectly classified: {incorrect}")
print()

print("Misclassifications:")
if incorrect == 0:
    print("  No misclassifications")
else:
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                print(f"  {cm[i, j]} {class_names[i]} sample(s) predicted as {class_names[j]}")
print()

print("Step 6: Save the model")

model_path = "model.joblib"
joblib.dump(model, model_path)

if os.path.exists(model_path):
    print(f"Model saved to '{model_path}'")
else:
    print(f"ERROR: '{model_path}' was not created")
print()


print("Step 7: Load the model and reuse it")

loaded_model = joblib.load(model_path)

loaded_pred = loaded_model.predict(X_test)
loaded_accuracy = accuracy_score(y_test, loaded_pred)

print(f"Original model accuracy: {accuracy:.4f}")
print(f"Loaded model accuracy:   {loaded_accuracy:.4f}")

identical = (y_pred == loaded_pred).all()
print(f"Predictions identical:   {identical}")
