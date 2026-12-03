# 🍷 Wine Intelligence 3.0

**The science behind every glass.**  
*Explainable machine learning · Virtual experimentation · Observational decision support*

## [Launch the live application](https://winequalitymodel-v2.streamlit.app/)

Individual machine learning course project | Python · scikit-learn · Streamlit · Plotly

## Executive summary

Wine Intelligence investigates whether physicochemical measurements can predict expert wine quality ratings and how those predictions can be made useful, interpretable and appropriately qualified. Rather than delivering only a trained model, the project combines a reproducible training workflow with a deployed interactive application for prediction, sensitivity analysis, historical benchmarking, constrained alternative-profile search and downloadable reports.

The final Random Forest model achieves a held-out mean absolute error (MAE) of **0.542 quality points**, RMSE of **0.697** and R² of **0.435**. A group-aware split conformal procedure targets 90% marginal prediction interval coverage; observed held-out coverage is **86.8%**. These results indicate useful but imperfect predictive information, not a replacement for expert tasting or laboratory validation.

## Contents

- [Objectives and specification](#objectives-and-specification)
- [Dataset](#dataset)
- [Machine learning methodology](#machine-learning-methodology)
- [Results and interpretation](#results-and-interpretation)
- [Uncertainty and reliability](#uncertainty-and-reliability)
- [Application guide](#application-guide)
- [Demonstration case studies](#demonstration-case-studies)
- [Architecture and reproducibility](#architecture-and-reproducibility)
- [Iterative development and AI collaboration](#iterative-development-and-ai-collaboration)
- [Validation](#validation)
- [Limitations and future work](#limitations-and-future-work)
- [Conclusion and references](#conclusion-and-references)

## Objectives and specification

The initial specification was to build an interactive regression application that accepts 11 chemical measurements, predicts a wine quality score, compares alternative algorithms and explains influential features. The project subsequently expanded to address uncertainty, unusual inputs and exploratory decision support.

Research questions:

1. How accurately can chemical measurements predict expert quality ratings?
2. Do nonlinear models outperform a constant mean baseline and linear alternatives?
3. Which measurements contribute most to predictive performance?
4. How does the model respond when individual measurements change?
5. Can similar observed profiles and constrained alternatives contextualize a prediction?
6. How can uncertainty and unfamiliar inputs be communicated without overstating reliability?

Success criteria include a reproducible training pipeline, leakage-aware evaluation, baseline comparison, interpretable outputs, a usable deployed interface and transparent limitations. The objective is educational exploration rather than a validated industrial optimization system.

## Dataset

Source: [Wine Quality Dataset — yasserh, Kaggle](https://www.kaggle.com/datasets/yasserh/wine-quality-dataset), file `WineQT.csv`.

The original dataset contains 1,143 observations and 13 columns: 11 predictors, the target `quality` and an identifier `Id`. The identifier is excluded from modeling. After removing it, 125 exact duplicate rows are removed, leaving 1,018 observations. The observed target scores range from 3 to 8, on the underlying 0–10 rating scale.

| Predictor | Meaning |
|---|---|
| Fixed acidity | Nonvolatile acidity |
| Volatile acidity | Volatile acid content |
| Citric acid | Citric acid content |
| Residual sugar | Sugar remaining after fermentation |
| Chlorides | Chloride content |
| Free sulfur dioxide | Free SO₂ content |
| Total sulfur dioxide | Total SO₂ content |
| Density | Liquid density |
| pH | Acidity on the pH scale |
| Sulphates | Sulphate content |
| Alcohol | Alcohol content |

Inputs must use the original dataset's measurement units; the application does not convert laboratory units. Quality is an expert sensory rating, not a direct chemical measurement. Regression is used to estimate a continuous score rather than force predictions into integer categories.

## Machine learning methodology

### Data preparation and leakage control

The V2 notebook normalizes feature names, excludes the identifier, removes exact duplicate records and groups identical chemical profiles. Group-aware splitting prevents identical predictor profiles from appearing across training, calibration and test partitions. This is stronger than a simple random row split, although it cannot eliminate unknown dependencies between related wines.

| Partition | Observations | Purpose |
|---|---:|---|
| Training | 610 | Model comparison and fitting; reference profiles |
| Calibration | 204 | Prediction interval radius and novelty threshold |
| Test | 204 | Held-out evaluation |
| Total | 1,018 | Clean dataset |

GroupShuffleSplit uses seeds 42 and 43; model selection uses five-fold GroupKFold within the training partition. Preprocessing is encapsulated in scikit-learn pipelines, including median imputation and standardization for linear and Ridge regression. Random Forest and Gradient Boosting do not require feature scaling for their tree splits. Reference-distance calculations use a separate scaler fitted on training reference profiles.

### Algorithms

| Model | Rationale |
|---|---|
| Mean baseline | Predicts training mean; establishes a minimum comparison |
| Linear Regression | Models additive linear relationships |
| Ridge Regression | Adds L2 coefficient regularization (alpha = 1) |
| Random Forest | Averages randomized decision trees to capture nonlinearities and interactions; 400 trees, minimum leaf size 2 |
| Gradient Boosting | Sequentially fits trees to improve residual prediction |

The selected model minimizes mean cross-validation MAE. It is then fitted on the training partition, with calibration and test observations excluded from fitting.

### Evaluation metrics

- **MAE** = mean of absolute differences between observed and predicted scores. Directly interpretable in quality points.
- **RMSE** = square root of mean squared errors; penalizes larger errors more heavily.
- **R²** = 1 − residual sum of squares / total sum of squares; measures improvement in squared error relative to predicting the evaluation-set mean. It is not classification accuracy.

## Results and interpretation

### Grouped five-fold cross-validation

| Model | Mean MAE ↓ | Fold standard deviation |
|---|---:|---:|
| **Random Forest** | **0.477** | 0.060 |
| Ridge Regression | 0.491 | 0.048 |
| Linear Regression | 0.491 | 0.048 |
| Gradient Boosting | 0.493 | 0.052 |
| Mean baseline | 0.665 | 0.037 |

Random Forest has the lowest mean CV MAE, approximately 28.3% below the mean baseline. Its advantage over the other trained models is modest relative to fold variability; the experiment does not establish statistically significant superiority.

### Held-out test results

| Metric | Value |
|---|---:|
| MAE | 0.542 |
| RMSE | 0.697 |
| R² | 0.435 |
| Target interval coverage | 90% |
| Observed interval coverage | 86.8% |

On average, predictions differ from observed ratings by approximately half a quality point. The model accounts for approximately 43.5% of the test-set variation under the R² definition. Substantial unexplained variation remains. These are the V2 evaluation results retained in V3; they should not be directly compared with V1 metrics as though the data splits were identical.

### Explainability: permutation importance

Each feature is shuffled on the held-out test set 20 times, and the change in MAE is measured. Larger positive values indicate greater model reliance under this evaluation.

| Feature | Mean increase in MAE | Shuffle SD |
|---|---:|---:|
| Alcohol | 0.1294 | 0.0152 |
| Sulphates | 0.0688 | 0.0126 |
| Volatile acidity | 0.0351 | 0.0077 |
| Total sulfur dioxide | 0.0178 | 0.0050 |
| Density | 0.0044 | 0.0017 |
| Free sulfur dioxide | 0.0023 | 0.0023 |
| Chlorides | 0.0022 | 0.0040 |
| Residual sugar | 0.0020 | 0.0029 |
| Citric acid | 0.0009 | 0.0026 |
| pH | -0.0005 | 0.0038 |
| Fixed acidity | -0.0034 | 0.0039 |

Alcohol, sulphates and volatile acidity are the strongest predictive features in this experiment. Near-zero or negative importance does not prove a feature is irrelevant: correlated predictors, finite sample variability and model behavior can affect importance. These values are global, not individual explanations or causal effects. Error bars represent variability, not confidence intervals.

Exploratory box plots and a correlation heatmap complement this analysis. Alcohol shows a positive association with quality, while volatile acidity shows a negative association. Correlation does not establish causation.

## Uncertainty and reliability

### Group-aware split conformal prediction

For each calibration chemical profile, the maximum absolute residual across its ratings is used as the nonconformity score. With m calibration groups and alpha = 0.10, the finite-sample quantile is the ordered score at rank ceil((m + 1)(1 − alpha)). The resulting radius is approximately 1.0605 quality points. The interval for a prediction p is [p − radius, p + radius].

The nominal target is 90% marginal coverage for new exchangeable profiles, not a 90% probability statement about a specific wine. On the 204 test observations, 177 are covered (86.76%); observed profile-level coverage is also 86.76%. The observed coverage is below the nominal target and must be reported rather than rounded up to 90%. Distribution shift can invalidate the exchangeability assumption.

### Unusual profile detection

The application calculates Euclidean distance to the nearest training reference profile in standardized feature space. The novelty threshold is the 95th percentile of calibration nearest-neighbor distances (approximately 2.249). An input is flagged if its distance exceeds this threshold or any feature falls outside its training range. These checks are heuristic and cannot guarantee accuracy or chemical feasibility. Optimization is blocked for flagged inputs. Prediction intervals may also be unreliable for unusual profiles.

## Application guide

Open the [live Streamlit application](https://winequalitymodel-v2.streamlit.app/). The sidebar provides seven pages and a shared wine profile. Expand **Wine profile**, enter measurements and click **Apply profile**. Reset to training medians or load an illustrative demonstration profile to explore the system.

| Page | Functionality |
|---|---|
| Overview | Project summary, test metrics and data partition visualization |
| Quality predictor | Predicted score, gauge, interval, novelty warning, input comparison and chemical fingerprint |
| Virtual laboratory | One-feature-at-a-time sensitivity curve with current input marker and unusual-scenario markers |
| Optimization | Constrained search of observed training profiles, predicted gain and before/after comparison |
| Benchmarking | Adjustable nearest-neighbor search and observed ratings |
| Data & model analytics | Feature box plots, correlation heatmap, CV comparison and permutation importance |
| Wine report | Personalized text and PDF exports |

The chemical fingerprint expresses measurements as empirical training percentiles from 0 to 100, not quality scores. The virtual laboratory evaluates 40 values between the training reference feature's fifth and 95th percentiles while holding other inputs fixed. Such combinations may not be chemically achievable.

### Constrained profile search

Rather than generating arbitrary chemical recipes, the engine searches observed training profiles. For each feature, the absolute standardized difference from the input must remain within the selected limit. The user can allow larger changes for selected properties and smaller changes elsewhere.

Candidates are ranked by `predicted gain − distance penalty × standardized Euclidean distance`. Only positive-gain, positive-objective candidates qualify; up to five are returned. The default selected features are volatile acidity, sulphates and alcohol, with limits of 0.75 and 0.25 standard deviations and penalty 0.10. No qualifying result is a valid outcome. Predicted gains are not guaranteed real-world improvements.

### Historical benchmarking and reports

Benchmarking uses 3–20 nearest training reference profiles (default five), with standardized distances and mean observed quality. Reference ratings are averaged for identical chemical profiles where applicable. Exact matches may be included, so this is contextual evidence, not independent validation.

The PDF and text reports summarize the applied profile, prediction, uncertainty, novelty status, five-neighbor benchmark and default constrained search. They use default search settings rather than the last custom optimization settings. Reports are deterministic templates, not LLM-generated assessments.

## Demonstration case studies

The following results were observed during interactive testing; they are illustrative scenarios, not additional independent model evaluations.

| Scenario | Observed result |
|---|---|
| Training-median profile | Prediction 5.77/10; interval 4.71–6.83; reference distance 0.89; not flagged |
| Increase volatile acidity from 0.53 to 1.30 | Prediction decreases from 5.77 to 5.14; fingerprint changes |
| Default constrained search | No qualifying alternative |
| Relaxed search: selected limit 1.50, other limit 0.75, penalty 0 | Best predicted gain +0.96, from approximately 5.77 to 6.73 |
| Unusual stress profile: volatile acidity 1.50 and residual sugar 14 | Prediction 5.83; distance 8.34; residual sugar outside training range; warning and search rejection |
| Five-neighbor benchmark of median profile | Mean observed rating 5.60 |
| Six-neighbor benchmark of median profile | Mean observed rating 5.67 |
| PDF export of median profile | One-page report with all 11 inputs and matching summary metrics |

The relaxed-search candidate is an observed training profile with multiple differences, including volatile acidity 0.26, sulphates 0.78 and alcohol 11.3. The gain cannot be attributed to any single feature or interpreted as a production recommendation.

## Architecture and reproducibility

```mermaid
flowchart TD
    A[WineQT.csv] --> B[Training notebook: cleaning and grouped splits]
    B --> C[Grouped CV and model fitting]
    C --> D[Calibration and held-out evaluation]
    D --> E[Saved model and CSV artifacts]
    E --> F[WineEngine]
    F --> G[Streamlit interface]
    G --> H[Prediction and interactive analytics]
    G --> I[Text and PDF reports]
```

### Repository structure

```text
.
├── README.md
├── Wine_Intelligence_ML.ipynb     # Original V1 workflow
├── Wine_Intelligence_V2.ipynb     # Final training methodology
├── app.py                        # V3 Streamlit interface
├── engine.py                     # Prediction, reliability, search and benchmarking
├── report.py                     # PDF generation
├── requirements.txt              # Runtime dependencies
├── .streamlit/config.toml        # Application theme
└── artifacts/
    ├── wine_model.joblib          # Fitted model and reference metadata
    ├── wine_data_clean.csv        # Clean dataset for analytics
    ├── feature_importance.csv
    ├── model_comparison.csv
    ├── reference_profiles.csv
    ├── reliability_metrics.csv
    ├── split_audit.csv
    └── versions.json
```

### Run locally

Download or clone this repository using GitHub's **Code** menu. Open a terminal in the repository root. Use Python 3.13 and create an isolated environment:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate with `.venv\Scripts\activate` instead. Keep the eight artifact files in `artifacts/`. The engine checks the scikit-learn version before loading the model. Only deserialize trusted joblib files; they can execute code when loaded.

### Reproduce training

1. Download `WineQT.csv` from the linked Kaggle dataset.
2. Open `Wine_Intelligence_V2.ipynb` in Google Colab or Jupyter and place the CSV in the expected working directory.
3. Run the notebook in order, including grouped split checks, model comparison, calibration, evaluation and artifact export. Notebook dependencies include matplotlib and seaborn in addition to the application dependencies.
4. Copy the eight generated files from `artifacts_v2/` into the application's `artifacts/` directory.
5. Match the runtime versions to the generated `versions.json` before deployment. Results may vary if dependency versions change.

For Streamlit Community Cloud, select the repository's `main` branch, entry point `app.py` and Python 3.13. The existing deployment is linked above. No API key or live LLM is required for application inference.

## Iterative development and AI collaboration

| Version | Scope | Reason for iteration |
|---|---|---|
| V1 | Initial regression notebook, model comparison, predictor and feature importance | Establish feasibility and a working ML baseline |
| V2 | Duplicate removal after ID exclusion, grouped evaluation, independent calibration, novelty detection, virtual laboratory, benchmarking and constrained search | Improve scientific rigor and communicate reliability rather than only point predictions |
| V3 | Burgundy/cream visual identity, gauge, percentile fingerprint, demonstration profiles, explicit apply action, candidate comparison and PDF export | Improve usability and make the artifact self-explanatory and shareable |

V3 retains the V2 model and evaluation artifacts; interface improvements do not constitute model retraining or improved test accuracy.

ChatGPT was used as a development assistant for specification refinement, code scaffolding, methodological discussion, debugging, interface design and documentation. The development process involved running notebooks, reviewing outputs, uploading artifacts, deploying updates through GitHub and testing the application interactively. Examples of iteration include recovering from a reset Colab runtime, correcting duplicate detection after removing the identifier, and retaining permutation importance after an optional SHAP integration encountered a compatibility error. SHAP is not a claimed final feature.

AI-generated suggestions and code were evaluated against observed notebook and application outputs. The final model is a conventional scikit-learn estimator, not a generative AI model. The README was also prepared with AI assistance using project artifacts and observed outputs. The project does not claim that every line was independently authored without assistance.

The workflow uses open-source libraries, Colab, GitHub and Streamlit Community Cloud. No paid inference API is required. Actual development time and monetary expenditure were not formally recorded in the available project evidence and are not estimated here.

## Validation

| Check | Observed outcome |
|---|---|
| Deployment and navigation | Application rendered with seven pages |
| Predictor | Default score and interval displayed |
| Dynamic inputs | Applying volatile acidity change updated prediction and fingerprint |
| Virtual laboratory | Alcohol sensitivity curve and current-value marker rendered |
| Constrained search | Both no-result and positive-gain scenarios demonstrated |
| Novelty handling | Out-of-range stress profile triggered warning; search returned no alternative |
| Benchmarking | Changing neighbor count updated table and mean |
| Analytics | Box plots, heatmap, model comparison and importance charts rendered |
| Report export | Actual PDF downloaded and inspected; default metrics and inputs matched |

These are manual functional and visual checks, not a comprehensive automated test suite, security audit or independent replication. The held-out metrics come from the training workflow; interactive examples do not establish external validity.

## Limitations and future work

- Small observational dataset with limited coverage of wine types and production conditions; external generalization is untested.
- Expert ratings are subjective and concentrated around middle scores; extreme quality predictions may be less reliable.
- Exact-profile grouping reduces one form of leakage but does not identify all potential batch or producer dependencies.
- Moderate R² and imperfect interval coverage leave substantial uncertainty.
- Correlation, permutation importance and sensitivity curves do not establish causal relationships.
- Reference distance is a heuristic; in-range profiles may still be unfamiliar or chemically implausible.
- Constrained search is limited to observed training profiles and model scores, not physical feasibility, regulatory compliance or production costs.
- Future work could include external validation, error analysis by quality level, improved uncertainty methods, local explanations, measurement-unit guidance and automated regression tests.

**Intended use:** educational research and model exploration only. Not a validated winemaking, additive recommendation or production decision system.

## Conclusion and references

Wine Intelligence demonstrates that physicochemical measurements contain useful information about expert wine ratings, while also showing the limitations of purely chemical prediction. Its contribution is the integration of model comparison, leakage-aware evaluation, uncertainty, interpretability and interactive exploration into a single accessible artifact. The final application makes both the model's capabilities and its limitations visible to the user.

Resources:

- [Kaggle Wine Quality dataset](https://www.kaggle.com/datasets/yasserh/wine-quality-dataset)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [Streamlit documentation](https://docs.streamlit.io/)
- [Plotly Python documentation](https://plotly.com/python/)
- [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification — Angelopoulos and Bates](https://arxiv.org/abs/2107.07511) (further reading)
- Project evidence: `Wine_Intelligence_V2.ipynb`, saved evaluation artifacts, V3 source code and interactive validation outputs.

**[Explore Wine Intelligence 3.0 live](https://winequalitymodel-v2.streamlit.app/)**
