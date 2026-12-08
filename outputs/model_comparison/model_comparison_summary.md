# Model Comparison Summary

## Test Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | AP | Size (KiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 88.16% | 100.00% | 40.49% | 0.5764 | 0.7248 | 0.5601 | 5.91 |
| Histogram Gradient Boosting | 88.00% | 97.76% | 40.64% | 0.5742 | 0.7202 | 0.6145 | 104.50 |
| Neural Network | 88.02% | 98.35% | 40.52% | 0.5739 | 0.7194 | 0.6137 | 19.06 |
| Random Forest | 88.16% | 100.00% | 40.49% | 0.5764 | 0.7241 | 0.6136 | 55,635.81 |

## Comparison Visualisations

### Performance Comparison

![Performance Comparison](metrics_comparison.png)

### Hyperparameter Tuning

![Hyperparameter Tuning](tuning_comparison.png)

### ROC Curves

![ROC Curves](roc_comparison.png)

### Precision-Recall Curves

![Precision-Recall Curves](pr_comparison.png)

### Confusion Matrices

![Confusion Matrices](confusion_matrix_comparison.png)

### Model Sizes

![Model Sizes](model_size_comparison.png)

### Performance vs Model Size

![Performance vs Model Size](performance_size_comparison.png)
