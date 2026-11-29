# Machine Learning Project Guidelines  
*Course: Introduction to Machine Learning*
---

# 3. Presentation Requirements

### Presentation duration
- **8–10 minutes presentation**
- **+ 3–5 minutes questions**

### Slides
- Maximum **10 slides**

### Suggested Slide Structure

1. **Introduction**
   - What problem are you solving?
   - Why is it interesting?

2. **Dataset**
   - Source of the data
   - Number of observations
   - Variables description

3. **Data Exploration**
   - Distributions
   - Correlations
   - Missing values
   - Key observations

4. **Feature Engineering**
   - Created variables
   - Transformations
   - Justification

5. **Modeling Approach**
   - Models tested
   - Training procedure
   - Hyperparameters

6. **Evaluation**
   - Metrics used
   - Performance comparison

7. **Results**
   - Model performance
   - Visualizations

8. **Discussion**
   - What worked
   - What did not work

9. **Conclusion**
   - Key insights
   - Possible improvements

---

# 4. Project Workflow (Recommended)

Students should follow this workflow when working on their project.

---

## Step 1 — Problem Definition

Clearly define:

- What you want to **predict or explain**
- What are the **input variables**
- What is the **target variable**

Examples:

| Task | Example |
|-----|------|
| Regression | Predict stock return |
| Time Series | Predict interest rates |

---

## Step 2 — Data Exploration

Before building models, you must **understand the dataset**.

Recommended steps:

- Inspect variables
- Plot distributions
- Check correlations
- Identify missing values
- Detect anomalies or outliers

Questions you should answer:

- Are there missing values?
- Are variables normally distributed?
- Are some variables strongly correlated?

---

## Step 3 — Data Preprocessing

Typical preprocessing tasks:

### Missing values
- Remove rows
- Imputation (mean, median, model-based)

### Feature scaling

Common methods:

- StandardScaler only GRU

---

## Step 4 — Feature Engineering

Feature engineering often **improves performance more than complex models**.

Examples:

### Financial features
- Returns
- Volatility
- Moving averages

### Time series features
- Lag variables
- Rolling statistics

### Text features
- TF-IDF
- Word embeddings


---

## Step 5 — Modeling

You are encouraged to **test multiple models**.

### Regression models

- Linear Regression

### Classification models

- XGBoost

### Neural networks

- GRU

---

## Step 6 — Model Evaluation

Choose evaluation metrics depending on the task.

### Regression

| Metric | Meaning |
|------|------|
| RMSE | Error magnitude |

---

## Step 7 — Model Interpretation

Understanding the model is **very important**.

You should attempt to analyze:

- Feature importance
- Model sensitivity
- Economic interpretation

Useful tools:

- SHAP
- LIME
- Feature importance plots