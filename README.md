# Pistachio Classification using K-Nearest Neighbors (KNN)

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn)
![Status](https://img.shields.io/badge/Status-Completed-success)
![Quera](https://img.shields.io/badge/Quera%20Score-100%2F100-brightgreen)

A machine learning classification project that uses the **K-Nearest Neighbors (KNN)** algorithm to distinguish between two varieties of pistachios: **Kirmizi** and **Siirt**.

This project was completed as part of the **Advanced Machine Learning** course offered by [Quera College](https://quera.org/college/landpage/9516/advanced-machine-learning).

The goal was to build a classification model using extracted morphological features of pistachio kernels, evaluate its performance, and predict the class labels of unseen samples.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Course Context](#course-context)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Model Configuration](#model-configuration)
- [Results](#results)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Technologies Used](#technologies-used)
- [Future Improvements](#future-improvements)
- [Acknowledgments](#acknowledgments)

---

## Project Overview

Pistachio varieties can differ in their physical and morphological characteristics. These differences can be used to develop machine learning models capable of identifying and classifying pistachio types.

In this project, a KNN classifier is trained to distinguish between two pistachio varieties based on 16 numerical features extracted from images.

The project covers the main stages of a supervised machine learning workflow:

- Loading and inspecting the dataset
- Separating features and target labels
- Splitting the data into training and validation sets
- Feature standardization
- Training a KNN classification model
- Evaluating performance using Weighted F1-score
- Generating predictions for unseen test samples

---

## Course Context

This project was completed as a practical exercise in the **Advanced Machine Learning** course on Quera College.

**Course:** [Advanced Machine Learning – Quera College](https://quera.org/college/landpage/9516/advanced-machine-learning)

**Exercise:** Pistachio Classification (KNN)

**Quera Evaluation Score:** 100/100

The implementation in this repository is my own work, developed as part of the course exercises.

---

## Dataset

The dataset contains measurements of two pistachio varieties:

- `Kirmizi_Pistachio`
- `Siit_Pistachio`

Each sample is represented by 16 numerical features describing the morphological properties of a pistachio kernel.

The dataset is divided into two files:

| File | Samples | Features | Description |
|---|---:|---:|---|
| `train.csv` | 1,718 | 16 + target | Labeled training data |
| `test.csv` | 430 | 16 | Unlabeled test data |

### Features

The dataset contains the following 16 features:

| Feature | Description |
|---|---|
| AREA | Area of the pistachio |
| PERIMETER | Perimeter |
| MAJOR_AXIS | Major axis length |
| MINOR_AXIS | Minor axis length |
| ECCENTRICITY | Eccentricity |
| EQDIASQ | Equivalent diameter |
| SOLIDITY | Solidity |
| CONVEX_AREA | Convex area |
| EXTENT | Extent |
| ASPECT_RATIO | Aspect ratio |
| ROUNDNESS | Roundness |
| COMPACTNESS | Compactness |
| SHAPEFACTOR_1 | Shape factor 1 |
| SHAPEFACTOR_2 | Shape factor 2 |
| SHAPEFACTOR_3 | Shape factor 3 |
| SHAPEFACTOR_4 | Shape factor 4 |

The target column in `train.csv` is:

```text
Class
```

Both CSV files are included in the `data/` directory to make the project easier to reproduce.

**Dataset note:** These files are provided as part of the Quera course exercise. Please refer to the course and original dataset terms for applicable usage and redistribution conditions.

---

## Project Workflow

### 1. Data Loading and Inspection

The training and test datasets are loaded using Pandas.

Initial inspection is performed to understand the dataset structure and check for missing values.

### 2. Feature and Target Separation

The target column (`Class`) is separated from the input features.

```python
y = train_data['Class']
X = train_data.drop(['Class'], axis=1)
```

### 3. Train-Validation Split

The training dataset is divided into training and validation subsets using an 80/20 split.

Stratified sampling is used to preserve the class distribution across both subsets.

```python
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

### 4. Feature Standardization

Since KNN is a distance-based algorithm, feature scaling is important.

`StandardScaler` is used to standardize the features.

The scaler is fitted only on the training data and then applied to the validation and test datasets using the same learned parameters.

```python
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
```

This approach prevents data leakage during validation.

### 5. Model Training

The KNN classifier is trained using the standardized training data.

### 6. Model Evaluation

The model is evaluated on the validation dataset using the Weighted F1-score.

### 7. Test Prediction

Finally, the trained model predicts the classes of the 430 unlabeled test samples.

The predictions are saved in a CSV file.

---

## Model Configuration

The KNN classifier is configured with the following hyperparameters:

| Parameter | Value | Description |
|---|---|---|
| Algorithm | KNN | K-Nearest Neighbors |
| `n_neighbors` | 19 | Number of nearest neighbors |
| `weights` | `distance` | Closer neighbors have greater influence |
| `p` | 1 | Manhattan distance |
| `metric` | `minkowski` | Distance metric |

The classifier is implemented using Scikit-learn:

```python
from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier(
    n_neighbors=19,
    weights='distance',
    p=1,
    metric='minkowski'
)
```

---

## Results

The model was evaluated using the Weighted F1-score on a stratified validation split.

### Validation Performance

| Metric | Score |
|---|---:|
| Weighted F1-score | **87.12%** |
| Validation samples | 344 |
| Correct predictions | 297 |
| Incorrect predictions | 47 |

### Quera Evaluation

| Evaluation | Result |
|---|---:|
| Quera Automated Grading | **100/100** |

The Quera grade represents the result of the submitted exercise, while the 87.12% score represents the model's performance on the local validation split. These are two different evaluations.

**Note:** The test dataset does not contain ground-truth labels, so its classification performance cannot be calculated from the provided files.

---

## Project Structure

```text
pistachio-classification/
│
├── data/
│   ├── train.csv
│   └── test.csv
│
├── pistachio_classification.ipynb
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## Getting Started

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Pooriya1998/pistachio-classification.git
```

### 2. Navigate to the Project Directory

```bash
cd pistachio-classification
```

### 3. Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Notebook

```bash
jupyter notebook
```

Open `pistachio_classification.ipynb` and run the notebook cells.

Make sure the `data/` directory remains in the project root so the notebook can access the CSV files.

---

## Technologies Used

- **Python** – Main programming language
- **NumPy** – Numerical computing
- **Pandas** – Data loading and manipulation
- **Scikit-learn** – Data preprocessing, KNN classification, and model evaluation
- **Jupyter Notebook** – Interactive development and experimentation
- **Joblib** – Model serialization

---

## Future Improvements

Some possible directions for extending this project include:

- Hyperparameter tuning using `GridSearchCV`.
- Using a Scikit-learn `Pipeline` to combine preprocessing and classification.
- Comparing KNN with other classifiers such as SVM, Logistic Regression, and Random Forest.
- Exploring feature selection and dimensionality reduction techniques such as PCA.
- Performing more detailed error analysis using confusion matrices and class-wise metrics.

---

## Acknowledgments

- [Quera College](https://quera.org/college/landpage/9516/advanced-machine-learning) for providing the course and practical exercise.
- The original pistachio dataset contributors for the underlying data used in this classification task.

---

**Author:** [Pouria Rahimzadeh](https://github.com/Pooriya1998)

If you find this project useful, feel free to explore the notebook and experiment with different KNN configurations.