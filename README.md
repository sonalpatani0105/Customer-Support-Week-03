# Customer Support Intelligence – Week 03

## Issue Category Classification using TF-IDF and DistilBERT

### 1. Project Overview

Week 03 focuses on developing an automated issue category classification system for customer support tickets.

The project trains and compares traditional machine learning models using TF-IDF and a transformer-based model using DistilBERT. The objective is to classify customer support tickets into 10 issue categories and evaluate model performance, particularly on less frequent categories.

### 2. Objectives

- Build a TF-IDF-based issue classification model.
- Train a balanced Logistic Regression model to address class imbalance.
- Fine-tune DistilBERT for issue category classification.
- Compare models using accuracy and macro F1-score.
- Evaluate recall for less frequent categories.
- Identify misclassified and potentially ambiguous tickets.
- Analyze topic and issue category relationships.

### 3. Dataset Information

The dataset contains 23,994 customer support tickets.

| Dataset | Records |
|---|---:|
| Training | 15,356 |
| Validation | 3,839 |
| Testing | 4,799 |
| **Total** | **23,994** |

**Input Features:**
- Subject
- Anonymized ticket body

The subject and anonymized body are combined to create the text input.

**Target Variable:** `reported_category`

The dataset contains 10 issue categories:

1. account_billing
2. alerts
3. attribution
4. bug_something_broken
5. connectors_integrations
6. dashboards_reports
7. how_to_question
8. other
9. security_concern
10. users_access

The `topic` column is retained for error analysis and is not used as a model input.

### 4. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Matplotlib
- Google Colab (GPU training)
- Jupyter Notebook

### 5. Model Implementation

**A. TF-IDF with Logistic Regression**

- Text converted into numerical features using TF-IDF.
- Maximum features: 20,000.
- N-gram range: (1, 2).
- Logistic Regression used for classification.

**B. Balanced TF-IDF Logistic Regression**

- Uses the same TF-IDF features.
- Applies `class_weight="balanced"`.
- Helps improve recognition of less frequent categories.

**C. DistilBERT**

- Pretrained model: `distilbert-base-uncased`
- Maximum sequence length: 128 tokens.
- Batch size: 16.
- Optimizer: AdamW.
- Learning rate: 2e-5.
- Training epochs: 2.
- Training performed using a Tesla T4 GPU.

### 6. Model Performance Comparison

The following results are based on the independent test dataset.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Normal TF-IDF | 63.97% | 49.20% |
| Balanced TF-IDF | 59.91% | 48.10% |
| DistilBERT | 64.58% | 50.19% |

DistilBERT achieved the highest test accuracy and macro F1-score among the three models.

### 7. Rare Category Evaluation

Recall was examined for less frequent issue categories, including:

- security_concern
- users_access
- account_billing
- attribution

The balanced TF-IDF model improved recognition of certain less frequent categories, while DistilBERT achieved the best overall macro F1-score.

This demonstrates that overall model performance and minority category recognition are both important evaluation considerations.

### 8. Error Analysis

The trained DistilBERT model was evaluated on 4,799 test tickets.

- Correct predictions: 3,099
- Misclassified tickets: 1,700

Error analysis included:

- Identifying the most common actual and predicted category combinations.
- Inspecting tickets classified as `other`.
- Examining potentially ambiguous category assignments.
- Comparing topic distribution with reported issue categories.

The analysis identified possible inconsistencies and overlaps in category labelling. These cases were retained for manual review rather than automatically relabelled.

### 9. Project Outputs

The `output/` directory contains:

- `distilbert_model/` – Trained DistilBERT model and tokenizer.
- `label_mapping.json` – Numerical label mapping.
- `model_comparison.csv` – Model performance comparison.
- `rare_category_recall.csv` – Rare category recall results.
- `misclassified_tickets.csv` – Incorrectly classified test tickets.
- `other_category_review.csv` – Tickets labelled as other for manual review.
- `topic_category_analysis.csv` – Topic and category analysis.
- `distilbert_confusion_matrix.png` – Confusion matrix visualization.
- `model_performance_comparison.png` – Model performance visualization.
- `rare_category_recall_comparison.png` – Rare category recall visualization.

The trained model weights are stored using Git LFS.

### 10. Conclusion

In Week 03, three classification approaches were implemented and evaluated: Normal TF-IDF, Balanced TF-IDF, and DistilBERT.

DistilBERT achieved the best overall test performance, with 64.58% accuracy and a 50.19% macro F1-score.

The analysis also highlighted challenges involving class imbalance, overlapping issue categories, and potentially inconsistent labels.

The project demonstrates the comparison of traditional machine learning and transformer-based approaches for customer support ticket classification.
