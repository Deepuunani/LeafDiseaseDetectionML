import os
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from feature_extraction import extract_features

# ==========================
# Dataset
# ==========================

DATASET_PATH = "dataset"

classes = {
    "Potato___Early_blight": 0,
    "Potato___healthy": 1,
    "Potato___Late_blight": 2
}

class_names = [
    "Early Blight",
    "Healthy",
    "Late Blight"
]

X = []
y = []

print("=" * 50)
print("Loading Dataset...")
print("=" * 50)

for folder, label in classes.items():

    folder_path = os.path.join(DATASET_PATH, folder)

    print(f"Reading {folder}...")

    for image in os.listdir(folder_path):

        image_path = os.path.join(folder_path, image)

        features = extract_features(image_path)

        if features is not None:

            X.append(features)
            y.append(label)

X = np.array(X)
y = np.array(y)

print("\nDataset Loaded Successfully")
print("Total Images :", len(X))
print("Feature Vector Size :", X.shape[1])

# ==========================
# Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ==========================
# Feature Scaling
# ==========================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeature Scaling Completed")
# ==========================
# Machine Learning Models
# ==========================

models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        min_samples_split=2,
        random_state=42
    ),

    "SVM": SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True,
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        weights="distance"
    )

}

accuracies = {}

best_model = None
best_accuracy = 0

print("\n" + "=" * 50)
print("Training Models")
print("=" * 50)

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    ) * 100

    accuracies[name] = accuracy

    print(f"{name} Accuracy : {accuracy:.2f}%")

    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_model = model

print("\n" + "=" * 50)
print("Training Completed")
print("=" * 50)

print(f"Best Model : {type(best_model).__name__}")
print(f"Best Accuracy : {best_accuracy:.2f}%")
# ==========================
# Create Output Folders
# ==========================

os.makedirs("saved_model", exist_ok=True)
os.makedirs("images", exist_ok=True)

# ==========================
# Save Best Model & Scaler
# ==========================

joblib.dump(
    best_model,
    "saved_model/best_model.pkl"
)

joblib.dump(
    scaler,
    "saved_model/scaler.pkl"
)

print("\nBest Model Saved")
print("Scaler Saved")

# ==========================
# Predictions
# ==========================

y_pred = best_model.predict(X_test)

# ==========================
# Classification Report
# ==========================

print("\n" + "="*50)
print("Classification Report")
print("="*50)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=class_names
    )
)

# ==========================
# Confusion Matrix
# ==========================

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(7,6))

plt.imshow(
    cm,
    cmap="Blues"
)

plt.title("Confusion Matrix")

plt.colorbar()

ticks = np.arange(len(class_names))

plt.xticks(
    ticks,
    class_names,
    rotation=20
)

plt.yticks(
    ticks,
    class_names
)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            color="black",
            fontsize=12
        )

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()

plt.savefig(
    "images/confusion_matrix.png",
    dpi=300
)

plt.close()

print("Confusion Matrix Saved")

# ==========================
# Accuracy Comparison Graph
# ==========================

plt.figure(figsize=(8,5))

bars = plt.bar(
    list(accuracies.keys()),
    list(accuracies.values())
)

plt.title("Algorithm Accuracy Comparison")
plt.xlabel("Machine Learning Algorithms")
plt.ylabel("Accuracy (%)")
plt.ylim(0,100)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x()+bar.get_width()/2,
        height+1,
        f"{height:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    "images/accuracy_comparison.png",
    dpi=300
)

plt.close()

print("Accuracy Comparison Graph Saved")

# ==========================
# Final Results
# ==========================

print("\n" + "="*50)
print("Final Results")
print("="*50)

for model_name, accuracy in accuracies.items():

    print(f"{model_name:20} : {accuracy:.2f}%")

print("\nBest Model :", type(best_model).__name__)
print(f"Best Accuracy : {best_accuracy:.2f}%")

print("\nTraining Completed Successfully!")