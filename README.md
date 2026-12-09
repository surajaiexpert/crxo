cyber-risk-xgboost-optimizer/
├── README.md
├── requirements.txt        ← library list (Step 6)
├── .gitignore
├── data/                   ← datasets (generated + dictionary)
├── src/                    ← core logic: FAIR, Monte Carlo, model, optimizer
├── app/                    ← Streamlit dashboard
├── notebooks/              ← experiments and plots
├── tests/                  ← test files
├── docs/                   ← design notes, diagrams
└── outputs/                ← saved models, charts, results

OK      pandas       version 3.1.1
OK      numpy        version 2.5.5
OK      scipy        version 1.18.1
OK      sklearn      version 1.9.1
OK      xgboost      version 3.4.1
OK      shap         version 0.54.1
OK      matplotlib   version 3.11.2
OK      plotly       version 7.1.0
OK      streamlit    version 1.67.0
OK      pulp         version 4.2.0


py -3.12 -m venv .venv

.venv\Scripts\activate

python -m pip install --upgrade pip

pip install -r requirements.txt

python src/check_setup.py

streamlit run app/streamlit_app.py