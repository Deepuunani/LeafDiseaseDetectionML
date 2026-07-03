# 🌿 Leaf Disease Detection using Machine Learning

A Machine Learning-based web application that detects potato leaf diseases from leaf images using image processing and feature extraction techniques. The project compares multiple Machine Learning algorithms and selects the best-performing model for prediction.

---

## Features

- Upload potato leaf images
- Detect:
  - Healthy
  - Early Blight
  - Late Blight
- Image preprocessing using OpenCV
- Feature extraction using:
  - RGB Color Histogram
  - Histogram of Oriented Gradients (HOG)
  - Local Binary Pattern (LBP)
- Compares multiple Machine Learning algorithms
- Displays prediction confidence
- Provides disease information and prevention tips
- Interactive Streamlit web application

---

## Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-learn
- Scikit-image
- Streamlit
- Matplotlib
- Joblib
- Pillow

---

## Machine Learning Algorithms

- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

---

## Dataset

**PlantVillage Dataset**

Classes Used:

- Potato Healthy
- Potato Early Blight
- Potato Late Blight

---

## Project Structure

```
LeafDiseaseDetectionML/
│
├── dataset/
│   ├── Potato___Early_blight/
│   ├── Potato___Late_blight/
│   └── Potato___healthy/
│
├── images/
│   ├── confusion_matrix.png
│   └── accuracy_comparison.png
│
├── saved_model/
│   ├── best_model.pkl
│   └── scaler.pkl
│
├── feature_extraction.py
├── train.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Model Performance

| Algorithm | Accuracy |
|-----------|-----------:|
| Random Forest | **90.26%** |
| Support Vector Machine (SVM) | **89.56%** |
| K-Nearest Neighbors (KNN) | **74.25%** |

**Best Model:** Random Forest

---

## Installation

### Clone the repository

```bash
git clone https://github.com/Deepuunani/LeafDiseaseDetectionML.git
```

### Navigate to the project folder

```bash
cd LeafDiseaseDetectionML
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Train the model

```bash
python train.py
```

### Run the application

```bash
streamlit run app.py
```

---

## Application Workflow

```
Leaf Image
     │
     ▼
Image Preprocessing
(OpenCV)
     │
     ▼
Feature Extraction
• RGB Histogram
• HOG
• LBP
     │
     ▼
Feature Scaling
(StandardScaler)
     │
     ▼
Machine Learning Models
├── Random Forest
├── Support Vector Machine
└── K-Nearest Neighbors
     │
     ▼
Best Model Selection
     │
     ▼
Disease Prediction
```

---

## Results

- Best Performing Model: **Random Forest**
- Best Accuracy Achieved: **90.26%**
- Multi-class classification of potato leaf diseases
- Automatic prediction with confidence score
- Disease information and prevention recommendations

---

## Future Enhancements

- Add more plant disease classes
- Improve feature engineering
- Deploy the application online
- Add downloadable PDF prediction reports
- Support real-time camera image prediction

---

## Author

**Deepika Tammireddygari**

- GitHub: https://github.com/Deepuunani
- LinkedIn: https://www.linkedin.com/in/deepika-tammireddygari-029a4a317

---

## License

This project is developed for educational and research purposes.