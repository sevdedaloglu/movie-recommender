# Movie recommender

Sevde Daloğlu · group 11-413a · course 413

Repository: https://github.com/sevdedaloglu/movie-recommender

A movie recommendation service on the public MovieLens small dataset. It serves classic models, simple product shelves, and a two-tower retrieval model through a FastAPI app, with pytest and a GitHub Actions workflow.

## What is included

- Content-based filtering on genres and tags (TF-IDF, cosine similarity)
- Item-item and user-user collaborative filtering
- Heuristic shelves: Bayesian popularity, also-liked, same genre, recently rated
- Two-tower neural retrieval, plus a hybrid ranker with a diversity pass
- Cold start: unknown users get the popularity shelf; an onboarding endpoint takes genres
- Holdout metrics (Precision@10, Recall@10, nDCG@10, coverage, novelty, diversity, RMSE)
- API tests and `.github/workflows/pytest.yml`

The written report is `REPORT.md`.

## Run

From the project folder, with the virtual environment that already has the dependencies:

```bash
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\train_and_evaluate.py
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

If you are creating the environment yourself: `py -3 -m venv .venv` then `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

Open http://127.0.0.1:8000 for the shelf page, or http://127.0.0.1:8000/docs for Swagger.

`train_and_evaluate.py` writes `artifacts/metrics.json` and `artifacts/two_tower.pt`. The API refits the classic models from the CSV files on startup and loads the two-tower checkpoint. The first startup after training takes a short while because the neighbor models are built in memory.

## Tests

```bash
.\.venv\Scripts\python.exe -m pytest
```

Tests use a six-movie fixture, so they do not download MovieLens and they do not need the checkpoint.

## Data

MovieLens ml-latest-small, GroupLens Research. Harper, F. M. and Konstan, J. A. (2015). The MovieLens Datasets: History and Context. The download script pulls it from https://files.grouplens.org/datasets/movielens/ml-latest-small.zip. The CSV files are not committed.
