"""
PROJECT 3: Cancer Detection
Algorithm: Support Vector Machine (SVM)
Dataset: Wisconsin Breast Cancer Diagnostic dataset (real data, 569 patients)
Goal: Predict whether a tumor is Malignant or Benign based on cell measurements.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Load the dataset
# -----------------------------
data = pd.read_csv("cancer.csv")
print("First 5 rows of data:")
print(data.head())
print(f"\nDataset shape: {data.shape}")

# -----------------------------
# Step 2: Select features (X) and target (y)
# We use the 8 main "mean" measurements to keep things simple.
# diagnosis: 0 = Malignant, 1 = Benign
# -----------------------------
features = [
    "mean_radius", "mean_texture", "mean_perimeter", "mean_area",
    "mean_smoothness", "mean_compactness", "mean_concavity", "mean_concave_points"
]
X = data[features]
y = data["diagnosis"]

# -----------------------------
# Step 3: Split into training and testing sets
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Step 4: Scale the features
# SVM works much better when all features are on the same scale.
# -----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Step 5: Create and train the model
# -----------------------------
model = SVC(kernel="linear")
model.fit(X_train_scaled, y_train)

# -----------------------------
# Step 6: Make predictions on test data
# -----------------------------
predictions = model.predict(X_test_scaled)

# -----------------------------
# Step 7: Evaluate the model
# -----------------------------
accuracy = accuracy_score(y_test, predictions)
cm = confusion_matrix(y_test, predictions)

print(f"\nAccuracy: {accuracy:.2f}")
print("Confusion Matrix:")
print(cm)

# -----------------------------
# Step 8: Predict for any new patient (easy to reuse)
# -----------------------------
def predict_cancer(mean_radius, mean_texture, mean_perimeter, mean_area,
                    mean_smoothness, mean_compactness, mean_concavity, mean_concave_points):
    new_patient = pd.DataFrame({
        "mean_radius": [mean_radius],
        "mean_texture": [mean_texture],
        "mean_perimeter": [mean_perimeter],
        "mean_area": [mean_area],
        "mean_smoothness": [mean_smoothness],
        "mean_compactness": [mean_compactness],
        "mean_concavity": [mean_concavity],
        "mean_concave_points": [mean_concave_points]
    })
    new_patient_scaled = scaler.transform(new_patient)
    result = model.predict(new_patient_scaled)[0]
    label = "Benign" if result == 1 else "Malignant"
    print(f"Prediction: {label}")
    return result

# To predict a new patient, call the function with 8 numbers:
# predict_cancer(mean_radius, mean_texture, mean_perimeter, mean_area,
#                mean_smoothness, mean_compactness, mean_concavity, mean_concave_points)
predict_cancer(14.0, 20.0, 90.0, 600.0, 0.1, 0.15, 0.1, 0.07)
predict_cancer(20.5, 25.0, 140.0, 1300.0, 0.13, 0.30, 0.35, 0.18)

# -----------------------------
# Step 9: Visualize the confusion matrix
# -----------------------------
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0, 1], ["Malignant", "Benign"])
plt.yticks([0, 1], ["Malignant", "Benign"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i][j], ha="center", va="center")
plt.colorbar()
plt.show()
