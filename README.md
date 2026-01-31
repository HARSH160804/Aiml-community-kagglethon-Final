# Kagglethon 2026 - Outage Risk Prediction

**Team:** Diet Coke  
**Members:** Harsh Amarnani, Suryanshi Singh

> An advanced ML pipeline for predicting outage risk using stacking ensemble with pseudo-labeling.

---

## Competition Overview

| Metric | Value |
|--------|-------|
| **Task** | Binary Classification |
| **Evaluation** | ROC-AUC |
| **Training Samples** | 7,500 |
| **Test Samples** | 2,500 |
| **Features** | 6 numerical features |

---

## Quick Start

```bash
# Step 1: Clean the data (creates train_clean.csv, test_clean.csv)
python3 data_cleaning.py

# Step 2: Run the solution
python3 solution.py
```

---

## Project Structure

```
├── train.csv              # Raw training data
├── test.csv               # Raw test data
├── train_clean.csv        # Cleaned training data (generated)
├── test_clean.csv         # Cleaned test data (generated)
├── sample_submission.csv  # Submission format
├── data_cleaning.py       # Data cleaning script
├── solution.py            # Main solution
├── submission.csv         # Output submission
└── README.md              # This file
```

---

## Full Pipeline Documentation

### **Stage 1: Data Cleaning & Preprocessing**

| Step | Technique | Implementation |
|------|-----------|----------------|
| **1.1** | Missing Value Analysis | Create binary indicators for each feature before imputation |
| **1.2** | Imputation | Median fill using `SimpleImputer(strategy='median')` |
| **1.3** | Outlier Handling | Clip values to 1st-99th percentile bounds |
| **1.4** | Distribution Normalization | Yeo-Johnson power transform for skewed features (skewness > 0.5) |

**Key Outputs:**
- `{feature}_missing` — Binary indicator for missing values
- `total_missing` — Count of missing features per row
- `{feature}_norm` — Normalized version of skewed features

---

### **Stage 2: Feature Engineering (150+ Features)**

| Category | Features Created | Description |
|----------|------------------|-------------|
| **Basic Statistics** | 8 | sum, mean, std, max, min, range, median, skew across all features |
| **Pairwise Interactions** | 60 | For each pair: sum, diff, product, ratio (15 pairs × 4 operations) |
| **Transforms** | 18 | log1p, sqrt, square for each of 6 features |
| **Percentile Ranks** | 6 | Rank-based features (0-1 scale) |
| **Z-Scores** | 6 | Standardized features using train statistics |
| **Binned Features** | 6 | Quintile bins (5 buckets per feature) |
| **Risk Indicators** | 5 | Domain-specific high/low flags + composite risk score |
| **Complex Ratios** | 4 | Cross-feature ratios and aggregates |

**Total: ~150+ engineered features**

---

### **Stage 3: Level-1 Models (Base Learners)**

We trained **7 diverse base models** using 10-Fold Stratified Cross-Validation:

| Model | Algorithm | Key Hyperparameters |
|-------|-----------|---------------------|
| **HGB-1** | HistGradientBoosting | max_iter=1000, max_depth=8, lr=0.02, L2=0.05 |
| **HGB-2** | HistGradientBoosting | max_iter=800, max_depth=6, lr=0.03, L2=0.1 |
| **HGB-3** | HistGradientBoosting | max_iter=1200, max_depth=5, lr=0.015, L2=0.2 |
| **GB** | GradientBoosting | n_estimators=600, max_depth=4, lr=0.02, subsample=0.75 |
| **RF** | RandomForest | n_estimators=600, max_depth=15, min_samples_leaf=3 |
| **ET** | ExtraTrees | n_estimators=600, max_depth=18, min_samples_leaf=3 |
| **LR** | LogisticRegression | C=0.3, max_iter=3000 (with RobustScaler) |

---

### **Stage 4: Stacking (Meta-Learner)**

```
┌─────────────────────────────────────────────────────────┐
│                    META-MODEL INPUT                      │
├─────────────────────────────────────────────────────────┤
│  • OOF predictions from 7 L1 models (7 features)        │
│  • Top 10 highest-variance original features            │
├─────────────────────────────────────────────────────────┤
│                    META-MODEL                            │
│         LogisticRegression(C=1.0, max_iter=2000)        │
├─────────────────────────────────────────────────────────┤
│                    OUTPUT                                │
│              Stacked probability predictions             │
└─────────────────────────────────────────────────────────┘
```

- **Why add original features?** Captures signal that base models might have missed
- **Why Logistic Regression?** Simple, fast, regularized — avoids overfitting at meta-level

---

### **Stage 5: Pseudo-Labeling (Semi-Supervised Learning)**

```
Test samples with HIGH confidence predictions (top/bottom 10%)
                        ↓
              Assign pseudo-labels
                        ↓
      Combine with original training data
                        ↓
         Retrain all L1 models
                        ↓
   Generate final blended predictions
              (60% pseudo + 40% original)
```

**Confidence Threshold:** 10% (samples with prediction > 90th or < 10th percentile)

---

## Results & Version History

| Version | CV Score | Technique |
|---------|----------|-----------|
| v1 | 0.699 | Basic ensemble |
| v2 | 0.704 | Enhanced features |
| v3 | 0.714 | Stacking |
| **v4** | **0.714** | **Stacking + Pseudo-labels (500 samples)** |

---

## Rationale / Why This Pipeline?

### **1. Why Median Imputation?**
- **Robustness to outliers** — Mean can be heavily skewed by extreme values
- **Simplicity** — More complex methods (KNN, iterative) showed no CV improvement
- **Missing indicators preserve signal** — The *fact* that a value is missing is often predictive

### **2. Why 1st-99th Percentile Clipping?**
- **Soft outlier handling** — Preserves data points instead of dropping them
- **Prevents model distortion** — Extreme values can dominate tree splits and gradient updates
- **Conservative bounds** — 1st/99th retains 98% of the distribution

### **3. Why Yeo-Johnson Transform?**
- **Handles negative values** — Unlike log transforms
- **Reduces skewness** — Many ML algorithms perform better on normally-distributed features
- **Invertible** — Can transform back for interpretation

### **4. Why 150+ Engineered Features?**
- **Captures non-linear relationships** — Products, ratios, and transforms
- **Ensemble models benefit from redundancy** — Different models pick different features
- **Risk indicators encode domain knowledge** — High Feature_3 and Feature_6 correlate with outage risk

### **5. Why 7 Diverse Base Models?**
- **Diversity reduces correlation** — Different algorithms make different errors
- **Gradient boosters (HGB, GB)** — Strong on tabular data, capture complex interactions
- **Tree ensembles (RF, ET)** — Robust, handle missing patterns well
- **Linear model (LR)** — Captures linear trends, provides regularization

### **6. Why 10-Fold CV Instead of 5-Fold?**
- **More stable OOF predictions** — Each model sees 90% of data during training
- **Better variance estimation** — More folds = more reliable CV score
- **Training time acceptable** — With efficient implementations (HistGradientBoosting)

### **7. Why Stacking with Logistic Regression?**
- **Simple meta-learner prevents overfitting** — Complex meta-models tend to overfit on 7 features
- **Learns optimal blend weights** — Adapts to each model's reliability
- **Fast and interpretable** — Easy to debug and tune

### **8. Why Pseudo-Labeling?**
- **Leverages unlabeled test data** — 2,500 additional samples of information
- **High-confidence samples only** — Minimizes label noise propagation
- **Conservative blend (60/40)** — Doesn't fully commit to pseudo-labels
- **Proven technique** — Widely used in Kaggle competitions for marginal gains

### **9. Why This Architecture Beats Simpler Approaches?**

| Approach | Limitation |
|----------|------------|
| Single model | High variance, misses diverse patterns |
| Simple averaging | Ignores model quality differences |
| Complex meta-model | Overfits on limited meta-features |
| No pseudo-labeling | Wastes test-time information |

**Our pipeline balances complexity and generalization** — leveraging multiple model perspectives while maintaining regularization at every stage.

---

## Dependencies

```bash
pip install pandas numpy scikit-learn
```

---

## Submission

After running `solution.py`, submit `submission.csv` to Kaggle.

---

*Created for Kagglethon 2026 Competition*
