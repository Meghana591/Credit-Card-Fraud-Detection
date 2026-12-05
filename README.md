# Credit Card Fraud Detection Using Machine Learning and Deep Learning

## Project Overview

This project focuses on detecting fraudulent credit card transactions using Traditional Machine Learning and Deep Learning techniques.

The main goal is to identify fraudulent transactions accurately while minimizing false predictions. Since fraudulent transactions are very rare compared to legitimate transactions, this project also addresses the problem of imbalanced datasets.

## Dataset Description

The project uses the Credit Card Fraud Detection dataset.

- Total transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Total features: 30
- Target variable: `Class`
  - `0` = Legitimate transaction
  - `1` = Fraudulent transaction

The dataset contains transaction time, amount, and anonymized features (V1–V28).

## Technologies Used

- Python
- Google Colab
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras

## Machine Learning Models

The following traditional machine learning algorithms were evaluated:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Random Forest
5. Extra Trees Classifier

## Deep Learning Models

The following deep learning approaches were implemented:

1. Multi-Layer Perceptron (MLP)
2. Deep MLP with Batch Normalization
3. Autoencoder

## Data Preprocessing

The project includes:

- Loading and understanding the dataset
- Checking missing values
- Exploring transaction distributions
- Scaling numerical features
- Handling class imbalance
- Splitting data into training and testing sets

## Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Precision-Recall AUC (PR-AUC)

These metrics help evaluate fraud detection performance, especially because the dataset is highly imbalanced.

## Results Summary

### Traditional Machine Learning

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 99.6541% | 31.03% | 82.65% | 45.13% |
| KNN | 99.7735% | 42.13% | 84.69% | 56.27% |
| Decision Tree | 99.8664% | 58.04% | 80.61% | 67.55% |
| Random Forest | 99.9491% | 90.59% | 78.57% | 84.15% |
| Extra Trees | 99.9315% | 79.80% | 80.61% | 80.20% |

### Deep Learning

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| MLP | 99.8402% | 52.32% | 80.61% | 63.45% |
| Deep MLP with BatchNorm | 99.8771% | 60.77% | 80.61% | 69.30% |
| Autoencoder | 98.8957% | 11.01% | 76.53% | 19.26% |

**Best Traditional ML Model:** Random Forest with an F1-score of 84.15%.

**Best Deep Learning Model:** Deep MLP with Batch Normalization with an F1-score of 69.30%.

## Conclusion

This project demonstrates how machine learning and deep learning techniques can be used to detect fraudulent credit card transactions.

Among the evaluated traditional machine learning models, Random Forest achieved the highest F1-score. Among the deep learning models, Deep MLP with Batch Normalization performed best based on F1-score.

The results show the importance of precision, recall, and F1-score when working with highly imbalanced datasets.

## How to Run the Project

1. Open the project notebook in Google Colab.
2. Upload the credit card fraud detection dataset.
3. Run the notebook cells in order.
4. Review the model training results and evaluation metrics.

## Author

**Meghana Ramarao**

University of Central Missouri

Course: CS5720 – Deep Learning
