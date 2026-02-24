# AI Trade Decision Support Platform (CDL Player Props) — Simulation

End-to-end **decision support** pipeline that predicts the probability a **Call of Duty League (CDL)** player will **hit (1) / miss (0)** a specific stat line, and explains the prediction using **SHAP + RAG**.

This is a blueprint: swap in your real dataset + features and keep **time-safe** evaluation (no leakage).

## What it does
- **Tabular ML prediction** (probability of hit):
  - XGBoost (trees) + PyTorch MLP (neural net)
  - Soft-vote ensemble (probability averaging)
- **Explainability**:
  - SHAP feature attributions (TreeExplainer on XGBoost)
- **RAG explanation**:
  - A local **FAISS vector DB** built from your curated text corpus
  - LLM writes a grounded explanation using: probability + SHAP + retrieved chunks
- **Serving / MLOps**:
  - FastAPI API endpoints
  - Dockerized
  - MLflow experiment tracking
  - Git-friendly structure

## Basic features used in this repo
- `player_map1_kills`
- `player_map2_kills`
- `player_series_kills`
- `player_series_kd`
- `opponent_strength` (1–10; 10 = toughest opponent)

Target:
- `target = 1` if the player **hit** the prop line
- `target = 0` if the player **missed**

## Quickstart (local)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-5"
export OPENAI_EMBEDDING_MODEL="text-embedding-3-small"
export ARTIFACT_DIR="./artifacts"
export DATA_PATH="./data/sample.csv"
export MLFLOW_TRACKING_URI="file:./mlruns"
```

### 1) Train models
```bash
python scripts/train_xgb.py
python scripts/train_torch.py
```

### 2) Build vector DB (RAG)
Add your CDL context docs to `data/rag_corpus/` (txt/md/html), then:
```bash
python scripts/build_vector_index.py
```

### 3) Run API
```bash
uvicorn ai_tds.api.main:app --reload --port 8000
```

Try:
```bash
curl -X POST http://localhost:8000/predict   -H "Content-Type: application/json"   -d '{"records":[{"player_map1_kills":23,"player_map2_kills":19,"player_series_kills":63,"player_series_kd":1.12,"opponent_strength":7}]}'
```

## Docker
```bash
docker compose up --build
```

## Notes / Safety
- This is *not* financial advice. It’s a technical decision-support demo.
- Keep both **features** and **retrieval context** time-safe (available before the match).
