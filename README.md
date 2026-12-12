# Explainable AI-Based Alzheimer's Disease Prediction Using Patient Lifestyle and Cognitive Data

Final Year Design Project (FYDP), Department of Computer Science and Engineering, Daffodil International University, December 2026.

This project builds an explainable machine learning framework that predicts an Alzheimer's disease (AD) diagnosis from routinely collected, low-cost patient data (demographics, lifestyle, medical history, clinical measurements, cognitive scores and symptoms). Beyond accuracy, it **measures the quality of the SHAP and LIME explanations themselves**: whether they agree, whether they are stable, whether they are faithful to the model, and whether the features they highlight carry real predictive signal.

## Repository contents

| Path | What it is |
| --- | --- |
| [`notebooks/Alzheimers_XAI_Full_Pipeline_f2.ipynb`](notebooks/Alzheimers_XAI_Full_Pipeline_f2.ipynb) | Google Colab notebook with the full pipeline (data, models, SHAP/LIME, explanation-quality analyses) |
| [`docs/FYDP_Final_Report_Alzheimers_XAI.pdf`](docs/FYDP_Final_Report_Alzheimers_XAI.pdf) | Final project report |
| [`docs/Final_Defense_Alzheimers_XAI.pptx`](docs/Final_Defense_Alzheimers_XAI.pptx) | Final defense presentation slides |
| [`index.html`](index.html) | **Alzheimer's Risk Explorer**: an interactive, self-contained demo page showing a risk estimate with a SHAP-style explanation as patient values are entered |
| [`requirements.txt`](requirements.txt) | Python libraries used by the notebook |

## Problem

AD is the most common cause of dementia, and diagnosis usually depends on neuroimaging and specialist assessment that are expensive or unavailable in low-resource settings such as many parts of Bangladesh. ML models on structured patient data offer a cheaper screening route, but clinicians need to trust *why* a model predicts what it does. Many prior studies on the same public dataset show SHAP/LIME plots as evidence of risk factors without checking whether those explanations are consistent, faithful, or backed by real signal. This project addresses that gap.

## Dataset

[Kaggle Alzheimer's Disease Dataset](https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset) (R. El Kharoua, 2024)

- 2,149 patients, 35 columns, no missing values
- Target `Diagnosis`: 1,389 No AD (64.6%) / 760 AD (35.4%)
- `PatientID` and `DoctorInCharge` removed, leaving **32 predictors**:

| Group | # | Features |
| --- | --- | --- |
| Demographic | 4 | Age, Gender, Ethnicity, EducationLevel |
| Lifestyle | 6 | BMI, Smoking, AlcoholConsumption, PhysicalActivity, DietQuality, SleepQuality |
| Medical history | 6 | FamilyHistoryAlzheimers, CardiovascularDisease, Diabetes, Depression, HeadInjury, Hypertension |
| Clinical measurements | 6 | SystolicBP, DiastolicBP, CholesterolTotal, CholesterolLDL, CholesterolHDL, CholesterolTriglycerides |
| Cognitive and functional | 5 | MMSE, FunctionalAssessment, MemoryComplaints, BehavioralProblems, ADL |
| Symptoms | 5 | Confusion, Disorientation, PersonalityChanges, DifficultyCompletingTasks, Forgetfulness |

> Note: recent work describes this dataset as synthetic, so results are not clinical claims and external validation is still needed.

## Methodology

1. **Leakage-free preprocessing**: identifiers removed; 80/20 stratified split (1,719 train / 430 test) before any scaling; `StandardScaler` fit on training data only (used for LR and SVM). **No synthetic oversampling** (no SMOTE).
2. **Six model families** (seed 42):

   | Model | Baseline setting | SHAP explainer |
   | --- | --- | --- |
   | Logistic Regression | `max_iter=1000`, standardized | LinearExplainer |
   | SVM | RBF, `probability=True`, standardized | KernelExplainer (k-means background) |
   | Random Forest | 200 trees | TreeExplainer |
   | XGBoost | `eval_metric=logloss` | TreeExplainer |
   | LightGBM | library defaults | TreeExplainer |
   | CatBoost | library defaults | TreeExplainer |

3. **Validation**: hold-out test set, stratified 5-fold cross-validation (scaling inside the pipeline), and `RandomizedSearchCV` tuning (5-fold, AUC) for the tree models.
4. **Explanations**: SHAP (summary, top-10 bar, force plot) and LIME local explanations, for the best model and for all six models.
5. **Explanation-quality analyses** (main contribution):
   - **SHAP–LIME agreement**: top-5 Jaccard and Spearman ρ on 50 test patients
   - **LIME stability**: same patient explained 10 times with different seeds
   - **Deletion fidelity**: remove top-k features chosen by SHAP, LIME or at random, retrain, and measure the AUC drop
   - **Signal audit**: 5-fold CV AUC of each model trained on each feature group alone

## Results

### Hold-out test set (430 patients)

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
| --- | --- | --- | --- | --- | --- |
| **LightGBM** | **0.9512** | **0.9456** | 0.9145 | **0.9298** | **0.9525** |
| XGBoost | 0.9488 | 0.9392 | 0.9145 | 0.9267 | 0.9467 |
| CatBoost | 0.9488 | 0.9333 | **0.9211** | 0.9272 | 0.9444 |
| Random Forest | 0.9442 | 0.9444 | 0.8947 | 0.9189 | 0.9402 |
| SVM | 0.8349 | 0.7914 | 0.7237 | 0.7560 | 0.8963 |
| Logistic Regression | 0.8163 | 0.7417 | 0.7368 | 0.7393 | 0.8854 |

- 5-fold CV confirms stability: LightGBM AUC **0.952 ± 0.007**; CatBoost has the highest CV accuracy (0.9558 ± 0.0033).
- Hyperparameter tuning did not improve on library defaults, so baseline models were kept.

### Explanation quality

| Model | SHAP–LIME top-5 Jaccard | Mean AUC drop (SHAP) | Mean AUC drop (LIME) | Mean AUC drop (random) |
| --- | --- | --- | --- | --- |
| LightGBM | 0.899 | 0.258 | 0.208 | 0.027 |
| XGBoost | 0.913 | 0.255 | 0.200 | 0.048 |
| CatBoost | 0.950 | 0.241 | 0.188 | 0.028 |
| Random Forest | 0.953 | 0.229 | 0.175 | 0.014 |
| SVM | 0.603 | 0.192 | 0.165 | 0.016 |
| Logistic Regression | 0.844 | 0.171 | 0.147 | 0.024 |

- **SHAP is more faithful than LIME for all six models.**
- LIME's top-5 was identical in 10 out of 10 repeated runs.

### Signal audit (5-fold CV AUC, LightGBM)

| Feature set | AUC |
| --- | --- |
| All 32 features | 0.952 |
| Cognitive and functional (5) only | 0.951 |
| All except top-5 | 0.496 |
| Lifestyle (6) | 0.517 |
| Demographic / Medical history / Clinical / Symptoms | ≈ 0.49–0.52 |

### Key findings

1. Tree ensembles clearly beat linear and kernel models; LightGBM is best (95.12% accuracy, AUC 0.9525).
2. SHAP and LIME agree strongly on the top-5 features for tree models (Jaccard 0.90–0.95), less for SVM (0.60).
3. SHAP is consistently more faithful than LIME in deletion tests.
4. Only five features carry predictive signal: **FunctionalAssessment, ADL, MMSE, MemoryComplaints, BehavioralProblems**. Every other group, including all lifestyle factors, performs at chance (AUC ≈ 0.50).
5. So lower-ranked SHAP features on this dataset are noise, and lifestyle-risk claims made from such rankings are not supported.

## How to run

**Google Colab (recommended)**

1. Open the notebook from `notebooks/` in Google Colab (CPU runtime is enough, no GPU needed).
2. Download `alzheimers_disease_data.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset) and upload it to the Colab session (or mount Google Drive).
3. Run all cells. The full notebook takes about 20–25 minutes and exports every table as CSV and every figure as a 300 dpi PNG. All random steps use seed 42, so results are reproducible.

**Locally**

```bash
pip install -r requirements.txt jupyter
jupyter notebook notebooks/
```

**Demo page**: open `index.html` in any browser.

## Limitations and future work

- The dataset is single-source and reportedly synthetic, so external validation on real, de-identified clinical data (for example from Bangladeshi hospitals) is needed, along with a repeat of the signal audit.
- Build a model that excludes clinical assessment scores to test whether earlier, cheaper prediction is possible.
- Extend agreement/stability analyses to all test patients and to other explainers; assess calibration and fairness across age, gender and ethnicity.

## Team

- **Md Mahadi Hasan Tanjid Talukdar**: data pipeline and model development
- **Md Mezba Alam**: explainability and evaluation (SHAP/LIME pipelines, agreement, stability, deletion fidelity, signal audit)

**Supervisor:** Arpita Ghose Tusi, Lecturer, Dept. of CSE, Daffodil International University
**Co-supervisor:** Md Assaduzzaman, Assistant Professor, Dept. of CSE, Daffodil International University

## Disclaimer

This is an academic research project. It is not a medical device and must not be used for clinical diagnosis.
