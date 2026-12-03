# Wine Intelligence 2.0
Explainable wine quality prediction and observational scenario exploration.

## Run
Use Python 3.13 and `pip install -r requirements.txt`, then `streamlit run app.py`.
On Streamlit Community Cloud select `app.py` and Python 3.13 in advanced settings. Keep all eight files in `artifacts/`. Only load the trusted model supplied with this project.

## Method
1,143 original rows; 125 exact duplicates removed after ID removal. 610 training, 204 calibration, 204 test observations. Random Forest selected using grouped CV. Test MAE 0.542, RMSE 0.697, R² 0.435. Split conformal target coverage 90%, observed test coverage 86.76%. Distance flags are heuristic, not guarantees. Optimization searches observed training profiles using standardized constraints; it does not prescribe chemical interventions. The report is template-generated, not an LLM.

Dataset: https://www.kaggle.com/datasets/yasserh/wine-quality-dataset
Training workflow: `Wine_Intelligence_V2.ipynb` (run with original WineQT.csv).
