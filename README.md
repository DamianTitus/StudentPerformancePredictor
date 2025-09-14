# Student Performance Predictor (Mini Project - VTU 5th Sem)

This is a minimal, easy-to-execute ML mini-project with a Streamlit web UI.

## Quick Start

```bash
# 1) Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

# 2) Install requirements
pip install -r requirements.txt

# 3) Train the model (uses data/sample_students.csv)
python train.py

# 4) Run the web app
streamlit run app.py
```

## Data Format

The training CSV must include:
```
attendance, ia1, ia2, ia3, assignment_avg, activity_score, final_score, final_grade
```
- `final_grade` is the classification label: `Excellent`, `Average`, or `Needs Improvement`.
- `final_score` is optional for reporting.

## Files
- `train.py` – trains multiple models, picks best, saves to `models/sp_predictor.joblib`
- `app.py` – Streamlit app for CSV upload and single prediction
- `utils.py` – shared constants and preprocessing pipeline
- `data/sample_students.csv` – small synthetic dataset to test
- `requirements.txt` – dependencies

## Notes
- Adjust features or add more data as you collect internal marks.
- For your synopsis: reference the block diagram and module table provided.
"# StudentPerformancePredictor" 
