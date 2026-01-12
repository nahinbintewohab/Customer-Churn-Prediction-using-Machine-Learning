# Customer Churn Prediction using Machine Learning

A comprehensive machine learning project to predict customer churn in the telecommunications industry using multiple classification algorithms.

## Project Overview

Telecom companies face significant revenue losses when customers discontinue their services. This project analyzes customer data to predict churn and compares the performance of four supervised learning algorithms: Logistic Regression, K-Nearest Neighbors (KNN), Decision Tree, and Random Forest Classifier.

## Dataset

**Telco Customer Churn Dataset** (Kaggle)
- Customer demographic information
- Account information (tenure, contract type, payment method)
- Service subscriptions (phone, internet, streaming)
- Billing information (monthly charges, total charges)
- Target variable: Churn (Yes/No)

## Business Problem

**Objective:** Predict whether a customer will churn to enable proactive retention strategies.

**Impact:**
- Reduce customer acquisition costs
- Improve customer lifetime value
- Enable targeted retention campaigns
- Minimize revenue loss

## Requirements

```
python>=3.8
pandas>=2.0.0
numpy>=1.23.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
imbalanced-learn>=0.11.0
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
├── churn_prediction.ipynb       # Main analysis notebook
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
├── data/
│   └── Telco-Customer-Churn.csv # Dataset
├── models/
│   ├── logistic_regression.pkl
│   ├── knn_model.pkl
│   ├── decision_tree.pkl
│   └── random_forest.pkl
└── results/
    ├── confusion_matrices/
    ├── roc_curves/
    ├── feature_importance.png
    └── model_comparison.csv
```

## Assignment Tasks

### Part 1: Data Understanding and Preparation

**Tasks:**
1. Load and explore the Telco Customer Churn dataset
2. Perform exploratory data analysis (EDA)
   - Check missing values and data types
   - Visualize churn distribution
   - Analyze feature relationships
3. Data preprocessing
   - Handle missing/blank values (TotalCharges)
   - Encode categorical variables
   - Scale numerical features
   - Split data into train/test sets

**Deliverables:**
- Data quality report
- EDA visualizations
- Cleaned and preprocessed dataset

### Part 2: Model Implementation

#### A. Logistic Regression
**Concepts Covered:**
- Sigmoid function and probability estimation
- Linear decision boundaries
- Binary classification approach

**Tasks:**
- Train logistic regression model
- Evaluate performance metrics
- Interpret coefficients

#### B. K-Nearest Neighbors (KNN)
**Concepts Covered:**
- Distance-based classification
- Impact of K value selection
- Importance of feature scaling

**Tasks:**
- Experiment with K values (3, 5, 7, 9)
- Compare performance across different K
- Analyze scaling impact

#### C. Decision Tree
**Concepts Covered:**
- Tree-based decision rules
- Feature splitting criteria
- Overfitting prevention

**Tasks:**
- Train decision tree classifier
- Tune hyperparameters (max_depth, min_samples_leaf)
- Visualize decision tree structure

#### D. Random Forest Classifier
**Concepts Covered:**
- Ensemble learning approach
- Bootstrap aggregating (bagging)
- Feature importance ranking

**Tasks:**
- Train Random Forest model
- Tune hyperparameters (n_estimators, max_depth, max_features)
- Compare with single decision tree
- Analyze feature importances

### Part 3: Model Evaluation

**Evaluation Metrics:**
- Confusion Matrix (TP, FP, TN, FN)
- Accuracy, Precision, Recall, F1 Score
- ROC Curve and AUC Score

**Comparative Analysis:**
- Performance summary table
- ROC curve comparison
- Metric trade-off discussion

**Key Questions:**
- Which model performs best?
- Precision vs Recall importance for business
- Interpretability vs Performance trade-offs

### Part 4: Insights and Conclusion

**Report Sections:**
1. Key factors influencing customer churn
2. Model recommendation for deployment
3. Business implications of prediction errors
4. Limitations and potential improvements

## Machine Learning Models

### 1. Logistic Regression
- **Type:** Linear classifier
- **Strengths:** Interpretable, fast training, probability outputs
- **Use Case:** Baseline model, coefficient analysis

### 2. K-Nearest Neighbors (KNN)
- **Type:** Instance-based learning
- **Strengths:** No training phase, non-parametric
- **Challenges:** Sensitive to scaling, computationally expensive

### 3. Decision Tree
- **Type:** Tree-based classifier
- **Strengths:** Highly interpretable, handles non-linear relationships
- **Challenges:** Prone to overfitting

### 4. Random Forest
- **Type:** Ensemble method
- **Strengths:** High accuracy, robust to overfitting, feature importance
- **Use Case:** Production deployment

## Usage

### Running the Analysis

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd customer-churn-prediction
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset:**
   - Download from Kaggle: [Telco Customer Churn Dataset](https://www.kaggle.com/blastchar/telco-customer-churn)
   - Place in `data/` folder

4. **Run the notebook:**
   ```bash
   jupyter notebook churn_prediction.ipynb
   ```

5. **Execute all cells sequentially**

## Key Results

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | XX% | XX% | XX% | XX | XX |
| KNN (K=5) | XX% | XX% | XX% | XX | XX |
| Decision Tree | XX% | XX% | XX% | XX | XX |
| Random Forest | XX% | XX% | XX% | XX | XX |

*(Fill with actual results after running analysis)*

### Top Churn Predictors
1. Contract type (month-to-month vs long-term)
2. Tenure (customer lifetime)
3. Monthly charges
4. Internet service type
5. Payment method

## Business Insights

### Cost of Prediction Errors

**False Positives (Predicted Churn, Actually Stayed):**
- Cost: Unnecessary retention incentives
- Impact: Reduced profit margins

**False Negatives (Predicted Stay, Actually Churned):**
- Cost: Lost customer and revenue
- Impact: Higher customer acquisition costs

**Recommendation:** Optimize for Recall to minimize false negatives, as retaining customers is more cost-effective than acquiring new ones.

### Retention Strategies
- Target high-risk customers with personalized offers
- Improve service quality for vulnerable segments
- Offer contract upgrades and bundled services
- Enhance customer support for specific demographics

## Model Deployment Recommendation

**Recommended Model:** Random Forest Classifier

**Justification:**
- Highest predictive accuracy
- Robust to overfitting
- Provides feature importance for business insights
- Good balance of precision and recall
- Handles non-linear relationships effectively

## Limitations & Future Improvements

### Current Limitations
- Limited to historical data patterns
- Doesn't capture real-time behavior changes
- Class imbalance may affect predictions
- Missing external factors (competitor actions, market trends)

### Potential Improvements
1. **Feature Engineering:**
   - Customer engagement metrics
   - Service usage patterns
   - Customer support interactions

2. **Advanced Techniques:**
   - Gradient Boosting (XGBoost, LightGBM)
   - Neural networks for complex patterns
   - Time-series analysis for behavioral trends

3. **Business Integration:**
   - Real-time prediction pipeline
   - A/B testing for retention strategies
   - Customer segmentation for targeted campaigns

4. **Handling Imbalance:**
   - SMOTE (Synthetic Minority Over-sampling)
   - Class weights adjustment
   - Ensemble methods

## Evaluation Metrics Explained

### Confusion Matrix
```
                Predicted
              No    Yes
Actual  No   [TN]  [FP]
        Yes  [FN]  [TP]
```

- **True Positive (TP):** Correctly predicted churn
- **True Negative (TN):** Correctly predicted no churn
- **False Positive (FP):** Predicted churn, but customer stayed
- **False Negative (FN):** Predicted no churn, but customer left

### Key Metrics
- **Accuracy:** (TP + TN) / Total
- **Precision:** TP / (TP + FP) - Of all predicted churns, how many actually churned?
- **Recall:** TP / (TP + FN) - Of all actual churns, how many did we catch?
- **F1 Score:** Harmonic mean of precision and recall
- **ROC-AUC:** Area under the ROC curve - overall model discrimination ability

## Learning Outcomes

- Data preprocessing and feature engineering techniques
- Implementation of multiple classification algorithms
- Model evaluation and comparison methodologies
- Business-driven model selection
- Understanding of classification metrics trade-offs
- Practical ML deployment considerations

## Deliverables Checklist

✅ Jupyter Notebook with complete code and explanations
✅ Data exploration and visualization
✅ Four trained ML models (Logistic Regression, KNN, Decision Tree, Random Forest)
✅ Comprehensive model evaluation with all metrics
✅ Confusion matrices and ROC curves for all models
✅ Feature importance analysis
✅ Model comparison table
✅ Business insights and recommendations report
✅ Deployment recommendation with justification

## Author

Nahin Binte Wohab

## References

- Dataset: [Telco Customer Churn - Kaggle](https://www.kaggle.com/blastchar/telco-customer-churn)
- Scikit-learn Documentation
- Machine Learning best practices for imbalanced datasets

## License

This project is created for educational purposes as part of a machine learning assignment on customer churn prediction.

## Contact

For questions or feedback, please reach out through the project repository or course platform.

---

**Note:** Remember to update the results table and analysis sections with actual findings after completing the project implementation.