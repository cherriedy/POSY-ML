# HYBRID FOOD RECOMMENDATION ENGINE (POSY-ML)

## System Overview

This repository implements an AI microservice for a restaurant ordering (F&B) system. It uses a Hybrid Recommendation
architecture that combines item content features with user behavior to deliver personalized recommendations in
real-time. The system is designed to be modular, scalable, and efficient, leveraging FastAPI for the API layer,
PostgreSQL for data storage, and Python libraries like scikit-learn and implicit for machine learning.

---

## Folder Structure

```text
POSY-ML/
│
├── src/
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py             # Environment variable management (ENV)
│   │   └── database.py           # Connection pool initialization for PostgreSQL (psycopg2)
│   │
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── payload.py            # Pydantic models for API request/response
│   │
│   ├── recommenders/
│   │   ├── __init__.py
│   │   ├── content_based.py      # TF-IDF & Cosine Similarity training module
│   │   ├── collaborative.py      # Alternating Least Squares (ALS) training module
│   │   └── personalize.py        # Real-time inference, hard/soft filtering & caching
│   │
│   ├── forecasters/
│   │   ├── __init__.py
│   │   ├── prophet_engine.py     # Batch ingredient forecasting using Prophet
│   │   └── prophet_config.py     # Prophet model configuration and hyperparameters
│   │
│   └── main.py                   # Application entrypoint, FastAPI endpoints
|
├── requirements.txt              # Python dependencies 
└── README.md                     # System architecture documentation
```

---

## Core

The system addresses two key problems in F&B recommendation: overcoming cold start and maximizing
cross-selling opportunities.

Content-Based Filtering (CBF) - handling Cold Start

- Technique: Apply NLP (TF-IDF vectorization) to product metadata.
- Mechanism: Compute cosine similarity between product vectors.
- Purpose: When a new product is added (no historical purchase data), this method finds similar
  items based on content alone for immediate recommendation.

Collaborative Filtering (CF) - maximizing Cross-Selling

- Technique: Matrix factorization using Alternating Least Squares (ALS) suited for sparse matrices.
- Mechanism: Learn from implicit feedback aggregated by the POS backend.
- Purpose: Discover latent co-purchase patterns that content-based signals can't capture.

Weighted Hybrid Scoring

Content and collaborative scores are stored separately and combined at query time or in the database with weights,
for example:

`Hybrid Similarity Score = (0.4 * Content_Score) + (0.6 * Collaborative_Score)`

This design balances culinary relevance with revenue-optimizing behavioral signals.

---

## Pipeline

The system separates offline training from online serving for performance and scalability.

- Offline Training (Batch Processing)

- Runs in the background (typically via cron during low-traffic hours).
- Input: full history of `session_product_interactions` and product metadata.
- Process: build a CSR interaction matrix and train ALS over several iterations.
- Output: batch upsert of similarity scores into `product_similarities`.

Online Serving (Real-time Personalization)

- Runs synchronously with millisecond latency for in-session personalization.
- Input: current product ID and the session_id of the table.
- Process:
    1. Candidate Generation: fetch Top-50 similar items from the `product_similarities` table.
    2. Hard Filtering: apply explicit session preferences (e.g., remove non-vegan items if Vegan mode is on).
    3. Soft Boosting: apply implicit session signals (e.g., spice preference, recent interactions) to boost scores.
- Output & Caching: use score accumulation to produce a final ranked list, cache results in the `recommendations`
  table for low-latency reads by the POS backend.

---

## API Endpoints Contract

Activate Content-Based Training

- Endpoint: `POST /api/recommend/content-based`
- Purpose: update content-based feature matrix. Runs as a background task.
- Payload: `{"product_id": "uuid", "force_recalculate_all": false}`

Ingredient Forecasting (Inventory)

- Endpoint: `POST /api/forecast/ingredients`
- Purpose: run the Prophet-based ingredient usage forecasting pipeline for the next N days.
- Payload: `{"forecast_days": 7}`

Note: the request model field is `forecast_days` (previously there was a typo `forcast_days`).

Activate Collaborative Filtering Training

- Endpoint: `POST /api/recommend/collaborative`
- Purpose: retrain collaborative filtering (typically via nightly cron).
- Payload: `{"force_recalculate_all": true, "top_k": 20}`

Trigger Real-time Inference (Personalize)

- Endpoint: `POST /api/recommend/personalize`
- Purpose: called when a customer interacts with a product; computes personalized results,
  caches them in the DB, and returns the resulting top-K list to NestJS.
- Payload: `{"session_id": "uuid", "current_product_id": "uuid", "top_k": 5}`

Environment & Development notes

- The application reads an `ENV` variable (from the OS environment or `.env`). If `ENV=dev` the
  FastAPI lifespan handler is enabled and will run offline training pipelines (content-based,
  collaborative, and forecasting) on startup. This is intended for development convenience only.

- To enable development-mode startup tasks, create a `.env` file at the project root with:

```dotenv
ENV=dev
DATABASE_URL="postgresql://pos:12345@localhost:5432/posdb"
```

- In production do NOT set `ENV=dev` so the startup training won't run automatically.

Running the server (development)

Install dependencies and run with uvicorn (from project root):

```bash
python -m pip install -r requirements.txt
uvicorn "src.main:app" --host 0.0.0.0 --port 8000 --reload
```

Troubleshooting

- If you saw this error during startup:

  TypeError: 'generator' object is not an async iterator

  it usually means a lifespan handler was defined as a regular generator but not as an async-context-manager. The codebase now enables a proper async lifespan handler only when `ENV=dev` to avoid this problem in production.

- If interactive plots fail with "Importing plotly failed. Interactive plots will not work.", install `plotly` if you need visualization: `python -m pip install plotly`.

Further work

- Prophet configuration has been considered for extraction to a config file (to keep model hyperparameters and explainers in one place). If you'd like, I can extract the Prophet parameters to `src/core/prophet_config.py` and document each parameter inline.

