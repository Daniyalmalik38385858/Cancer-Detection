# Project 3: Cancer Detection

Algorithm: Support Vector Machine (SVM)
Dataset: cancer.csv — the real Wisconsin Breast Cancer Diagnostic dataset
(569 patients, 30 real cell-measurement features, originally from the UCI Machine
Learning Repository, donated by researchers at the University of Wisconsin)
diagnosis: 0 = Malignant, 1 = Benign

## Files
- cancer_detection.py — script version
- cancer_detection.ipynb — notebook version (same steps, runs cell by cell)
- cancer.csv — dataset (full 30 features included; script uses 8 of them for simplicity)

## Setup in VS Code

1. Put all files in one folder, open the folder in VS Code.
2. Open a terminal in VS Code.
3. Install required libraries (skip if already installed):
   pip install pandas scikit-learn matplotlib
4. Run the script:
   python cancer_detection.py
   OR open cancer_detection.ipynb and run cells with Shift+Enter.

## What it does
1. Loads the dataset (569 real patient records).
2. Uses 8 "mean" measurements (radius, texture, perimeter, area, smoothness,
   compactness, concavity, concave points) as inputs.
3. Splits data into training (80%) and testing (20%) sets.
4. Scales the features (important for SVM).
5. Trains an SVM model with a linear kernel.
6. Evaluates it using Accuracy and a Confusion Matrix (typically ~94% accurate).
7. Predicts Malignant/Benign for 2 sample patients using a reusable function.
8. Shows the confusion matrix as a heatmap.

## Predict a new patient
predict_cancer(mean_radius, mean_texture, mean_perimeter, mean_area,
               mean_smoothness, mean_compactness, mean_concavity, mean_concave_points)

Example:
predict_cancer(15.0, 18.0, 95.0, 700.0, 0.11, 0.18, 0.15, 0.09)

## Note on the dataset
This is real medical research data, not synthetic. Larger mean_radius,
mean_area, and mean_concavity values tend to be associated with malignant tumors.

## Next step
Once this runs successfully, tell me and I will give you Project 4: Spam Email Detector.
