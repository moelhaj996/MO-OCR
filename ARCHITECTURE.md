# MO-OCR Architecture

## Overview

MO-OCR is a microservice-based document intelligence system built around a
self-refining OCR pipeline. The architecture is designed for:

- **High throughput**: asynchronous task queuing via Celery/Redis
- **Accuracy**: multi-model routing + autonomous correction loop
- **Observability**: structured logs, Flower dashboard, presigned result URLs
- **Portability**: Docker Compose for development, Kubernetes for production

---

## High-Level Data Flow

```
Client (HTTP)
     │
     │  POST /api/v1/documents/process
     ▼
┌────────────────────┐
│   FastAPI Server   │  ─── stores job metadata ──▶  PostgreSQL
│   (api container)  │  ─── uploads raw file ──────▶  MinIO
└────────┬───────────┘
         │  enqueue task
         ▼
┌─────────────────────┐
│   Redis Broker      │
└────────┬────────────┘
         │  consume task
         ▼
┌────────────────────────────────────────────────────────────────────┐
│                    Celery Worker                                    │
│                                                                     │
│  ┌──────────┐   ┌───────────────┐   ┌─────────┐   ┌───────────┐  │
│  │Ingestion │──▶│ Layout (LMv3) │──▶│   OCR   │──▶│Refinement │  │
│  │Processor │   │               │   │ Engine  │   │   Loop    │  │
│  └──────────┘   └───────────────┘   └─────────┘   └─────┬─────┘  │
│                                                           │        │
│  ┌──────────┐   ┌───────────────┐                        │        │
│  │  Output  │◀──│ NLP Processor │◀───────────────────────┘        │
│  │Generator │   │  (CamelBERT)  │                                  │
│  └──────────┘   └───────────────┘                                  │
│       │                                                             │
│       └─── upload result JSON ──▶ MinIO                            │
│       └─── update job status ───▶ PostgreSQL                       │
└────────────────────────────────────────────────────────────────────┘
         │
         │  GET /api/v1/documents/{id}/result
         ▼
    Client (HTTP) ◀─── presigned MinIO URL in response
```

---

## Component Breakdown

### 1. Ingestion (`pipeline/ingestion/processor.py`)

Converts uploaded files into ordered lists of PIL Image objects:

| Input Type | Handling |
|------------|----------|
| `image/png`, `image/jpeg`, `image/webp` | Direct PIL open → single image |
| `image/tiff` | Direct PIL open → single image |
| `application/pdf` | pdf2image + Poppler → one image per page |

Resolution: 300 DPI for PDF rasterisation (configurable).

---

### 2. Layout Analysis (`pipeline/layout/analyzer.py`)

**Model**: `microsoft/layoutlmv3-base`

LayoutLMv3 is a multimodal Transformer that jointly processes text tokens,
image patches, and 2D positional bounding-box embeddings.  It classifies
each token into region types (title, text, figure, table, list).

The analyzer:
1. Runs token classification on the full page image
2. Groups tokens into contiguous bounding-box regions
3. Crops each region for downstream OCR

**Fallback**: When the model is unavailable (CI, low-memory), the entire page
is treated as a single text region.

---

### 3. OCR Engine (`pipeline/ocr/engine.py`)

**Routing logic**:

```
image_entropy ≥ 0.5?
  YES → Qwen-VL-Chat  (complex, handwritten, mixed-script)
  NO  → TrOCR         (fast, printed Arabic/Latin)
```

| Model | Strength | Weakness |
|-------|----------|----------|
| `microsoft/trocr-base-printed` | Fast, high CER on clean print | Poor on degraded scans |
| `Qwen/Qwen-VL-Chat` | Handles complex layouts, multi-lingual | Slower, higher GPU memory |

Both models are lazily loaded on first use.

---

### 4. Self-Refinement Loop (`pipeline/refinement/loop.py`)

Core research contribution.  Implements Algorithm 1 from the thesis:

```
Input:  image_crop, text, confidence
Output: RefinementResult{final_text, status, similarity_score}

1. IF confidence ≥ θ_conf (0.75):
     RETURN (text, "original", None)

2. FOR i in 1..max_iterations:
     critique_text ← Qwen-VL(image, prompt="correct: " + text)
     similarity    ← SentenceBERT.cos_sim(text, critique_text)

     IF similarity ≥ θ_sim (0.6):
       RETURN (critique_text, "auto_corrected", similarity)
     ELSE:
       RETURN (critique_text, "needs_human_review", similarity)

3. RETURN (text, "needs_human_review", None)
```

All events are persisted to `refinement_logs` for offline analysis.

---

### 5. NLP Processor (`pipeline/nlp/processor.py`)

**NER**: `CAMeL-Lab/bert-base-arabic-camelbert-ca-ner`
- Entity types: PER (person), ORG (organisation), LOC (location), MISC

**Keyword extraction**: TF-IDF via scikit-learn; Jaccard frequency fallback.

**Summarisation**: Extractive — first 3 sentences (generative summarisation
can be plugged in without API changes).

---

### 6. Storage (`storage/minio_client.py`)

- Raw uploads stored at `<bucket>/<job_id>`
- Result JSON stored at `<bucket>/results/<job_id>.json`
- Presigned URLs generated with `timedelta` expiry (not int)
- Bucket auto-created on first upload

---

### 7. API Layer (`api/`)

```
POST   /api/v1/documents/process          Accept file → queue job → return job_id
GET    /api/v1/documents/{job_id}/status  Poll job status
GET    /api/v1/documents/{job_id}/result  Retrieve full structured result
POST   /api/v1/documents/compare          Semantic similarity comparison
GET    /health                            Service health (db + redis + minio)
```

Interactive docs: `http://localhost:8000/docs`

---

## Database Schema

```
┌──────────────────────────────────────────────────┐
│  jobs                                            │
├──────────────────────────────────────────────────┤
│  id             VARCHAR(36) PK                   │
│  filename       VARCHAR(512)                     │
│  status         ENUM (pending|processing|        │
│                       completed|failed)          │
│  storage_key    VARCHAR(1024)                    │
│  result_key     VARCHAR(1024)                    │
│  error_message  TEXT                             │
│  created_at     TIMESTAMP                        │
│  updated_at     TIMESTAMP                        │
└────────────────────────┬─────────────────────────┘
                         │ 1:N
┌────────────────────────▼─────────────────────────┐
│  refinement_logs                                 │
├──────────────────────────────────────────────────┤
│  id                 SERIAL PK                    │
│  job_id             VARCHAR(36) FK → jobs.id     │
│  region_index       INT                          │
│  original_text      TEXT                         │
│  corrected_text     TEXT                         │
│  ocr_confidence     FLOAT                        │
│  similarity_score   FLOAT                        │
│  refinement_status  ENUM (original|              │
│                          auto_corrected|         │
│                          needs_human_review)     │
│  iteration          INT                          │
│  created_at         TIMESTAMP                    │
└──────────────────────────────────────────────────┘
```

---

## Kubernetes Topology

```
                        ┌───────────────────┐
                        │  Ingress (nginx)  │
                        │  moocr.example.com│
                        └────────┬──────────┘
                                 │
                    ┌────────────▼───────────┐
                    │   moocr-api Service    │
                    │   (ClusterIP :80)      │
                    └────────────┬───────────┘
                                 │
              ┌──────────────────┴──────────────────┐
              │             Deployment              │
              │  replicas: 2                        │
              │  ┌──────────────┐ ┌──────────────┐ │
              │  │  api pod 1   │ │  api pod 2   │ │
              │  └──────────────┘ └──────────────┘ │
              └─────────────────────────────────────┘
                         │                │
              ┌──────────▼──────────┐    ┌▼──────────────────┐
              │     Redis Service   │    │  PostgreSQL Svc   │
              │  (ClusterIP :6379)  │    │  (Headless :5432) │
              └──────────┬──────────┘    └───────────────────┘
                         │
              ┌──────────▼──────────────────────────────────┐
              │         moocr-worker Deployment             │
              │  replicas: 3                                │
              │  ┌─────────┐ ┌─────────┐ ┌─────────┐      │
              │  │worker-1 │ │worker-2 │ │worker-3 │      │
              │  └─────────┘ └─────────┘ └─────────┘      │
              │  PVC: moocr-model-cache (HF models)        │
              └─────────────────────────────────────────────┘
```

---

## Configuration Reference

All settings are controlled via environment variables (loaded by `pydantic-settings`):

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `postgresql+psycopg2://moocr:moocr@localhost:5432/moocr` | PostgreSQL DSN |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection |
| `MINIO_ENDPOINT` | `localhost:9000` | MinIO server |
| `MINIO_ACCESS_KEY` | `minioadmin` | MinIO access key |
| `MINIO_SECRET_KEY` | `minioadmin` | MinIO secret key |
| `OCR_CONFIDENCE_THRESHOLD` | `0.75` | Below this → trigger refinement |
| `SIMILARITY_ACCEPTANCE_THRESHOLD` | `0.6` | Below this → needs_human_review |
| `MAX_REFINEMENT_ITERATIONS` | `3` | Max critique loops per region |
| `LOG_LEVEL` | `INFO` | Application log level |

---

## Extending the Pipeline

The pipeline is designed for easy extension:

1. **New OCR model**: Add a method to `OCREngine`, update `run()` routing logic
2. **New layout detector**: Implement the `analyze(image) -> list[LayoutRegion]` interface
3. **New NLP task**: Add a method to `NLPProcessor`, surface in `NLPOutput`
4. **New storage backend**: Replace `minio_client.py` with the same upload/presign interface
