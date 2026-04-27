# 🏥 Insurance Claim Amount Prediction

> **Internship Task — Machine Learning**  
> Predicting medical insurance claim amounts using Linear Regression on the Medical Cost Personal Dataset.

---

## 📌 Task Objective

Estimate the medical insurance claim amount based on patient personal attributes (age, BMI, smoking status, region, etc.) using a supervised regression approach.

---

## 📂 Dataset

**Medical Cost Personal Dataset**  
- **Rows:** 1,340 patient records  
- **Target:** `claim` — insurance claim amount in USD  
- **Features:**

| Feature | Type | Description |
|---------|------|-------------|
| age | Numeric | Patient age |
| gender | Categorical | male / female |
| bmi | Numeric | Body Mass Index |
| bloodpressure | Numeric | Blood pressure reading |
| diabetic | Categorical | Yes / No |
| children | Numeric | Number of dependents |
| smoker | Categorical | Yes / No |
| region | Categorical | southeast / southwest / northwest / northeast |

---

## 🔬 Approach

### 1. Data Cleaning
- Removed irrelevant ID columns (`index`, `PatientID`)
- Dropped 8 rows with missing `age` or `region` values (< 1% of data)

### 2. Feature Engineering
- Label-encoded all categorical variables: `gender`, `diabetic`, `smoker`, `region`

### 3. Exploratory Data Analysis (EDA)
- Claim distribution histogram with KDE
- Age vs Claim scatter (coloured by smoking status)
- BMI vs Claim scatter (coloured by smoking status)
- Claim boxplot by smoking status
- Full feature correlation heatmap

### 4. Model Training
- **Algorithm:** Linear Regression (scikit-learn)
- **Split:** 80% train / 20% test (random_state=42)
- **Features used:** all 8 engineered features

### 5. Evaluation
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² (Coefficient of Determination)
- Actual vs Predicted scatter plot
- Feature coefficient bar chart
- Residual plot

---

## 📊 Results & Insights

### Model Performance

| Metric | Value |
|--------|-------|
| **MAE** | $4,969 |
| **RMSE** | $6,325 |
| **R²** | 0.7225 |

The model explains **72.25%** of the variance in insurance claim amounts — a strong baseline result for Linear Regression.

### Key Insights

1. 🚬 **Smoking status** is the single most powerful predictor — smokers incur approximately **$20,578 more** in claims than non-smokers on average.
2. ⚖️ **BMI** positively correlates with claim amount (+$320 per unit of BMI), with the effect amplified among smokers.
3. 🎂 **Age** has a consistent positive effect — each additional year adds ~$15 to expected claims.
4. 👶 **Number of children** adds ~$813 per dependent.
5. 💉 **Blood pressure** shows a moderate positive association with higher claims.
6. The combination of **smoker + high BMI** drives the most extreme claim amounts in the dataset.

---

## 📁 Repository Structure

```
├── insurance_data.csv                    # Raw dataset
├── insurance_claim_prediction.ipynb     # Full Jupyter Notebook
└── README.md                            # This file
```

---

## 🛠️ Tools & Libraries

- Python 3.11
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- Jupyter Notebook

---

## 🚀 How to Run

```bash
# Clone the repository
git clone https://github.com/<your-username>/insurance-claim-prediction.git
cd insurance-claim-prediction

# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn jupyter

# Launch the notebook
jupyter notebook insurance_claim_prediction.ipynb
```

---

## 🔮 Future Improvements

- Regularization (Ridge / Lasso) to improve generalization
- Non-linear models: Random Forest, XGBoost
- Feature engineering: interaction terms (e.g., `smoker × bmi`)
- Cross-validation for robust performance estimates

---

*Prepared as part of a Machine Learning Internship Task.*
