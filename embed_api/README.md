# Embedding Model API

Standalone FastAPI service for generating text embeddings (`SentenceTransformer`), designed to run on a dedicated machine (CPU or NVIDIA GPU) and be called by the Discord bot over HTTP.

## Setup

### Linux / macOS (CPU or Linux CUDA)
```bash
cd embed_api
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows + NVIDIA GPU
Install CUDA-enabled PyTorch first (check latest CUDA wheel at https://pytorch.org/get-started/locally/):
```powershell
cd embed_api
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and set `EMBED_API_KEY`:
```bash
cp .env.example .env
```

## Run

```bash
uvicorn app:app --host 127.0.0.1 --port 8080
```

On Linux CPU, you can also run with low CPU priority so other apps stay responsive:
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

