# ServiceMate

Appliance repair assistant. See `plan.md` (plan) and `docs/design.md` (design).

Setup (PowerShell):
```
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # add keys
streamlit run app/streamlit_app.py
```
Find your tasks: search for `TODO[M1]`, `TODO[M2]`, `TODO[M3]`, `TODO[M4]`.
