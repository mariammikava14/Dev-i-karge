# Embedding Model API

Standalone FastAPI service for generating text embeddings (`SentenceTransformer`), designed to run on a dedicated CPU or NVIDIA GPU machine and be called by the Discord bot over HTTP.

## Structure

```text
embed_api/
├── app.py            # FastAPI entrypoint, lifespan, /health and /embed routes
├── auth.py           # X-API-Key authentication dependency
├── config.py         # Typed settings loaded from .env / environment variables
├── schemas.py        # Pydantic request/response models & validation
├── service.py        # SentenceTransformer loader + single-thread inference queue
├── requirements.txt
└── .env.example
```

## Setup

### Linux / macOS / WSL2 (CPU or Linux CUDA)
```bash
cd embed_api
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows + NVIDIA GPU
Install CUDA-enabled PyTorch first (check latest wheel at https://pytorch.org/get-started/locally/):
```powershell
cd embed_api
python -m venv .venv
.venv\Scripts\activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and set `EMBED_API_KEY`:
```bash
cp .env.example .env
```

## Run

From inside `embed_api/`:
```bash
uvicorn app:app --host 127.0.0.1 --port 8080
```
Or from the repository root:
```bash
uvicorn embed_api.app:app --host 127.0.0.1 --port 8080
```
On Linux CPU, optionally run with lower CPU priority so other apps stay responsive:
```bash
nice -n 10 uvicorn app:app --host 127.0.0.1 --port 8080
```

## Example Request

```bash
curl -X POST http://127.0.0.1:8080/embed \
  -H "Content-Type: application/json" \
  -H "X-API-Key: change_me_to_a_strong_secret" \
  -d '{
    "texts": ["The exam will be held on June 25."],
    "prefix": "passage"
  }'
```

Interactive Swagger docs: http://127.0.0.1:8080/docs
