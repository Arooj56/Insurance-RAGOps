
# Insurance RAGOps — Insurance Policy Question Answering

An AI-powered Retrieval-Augmented Generation (RAG) application for answering questions about insurance policy documents. The system uses **FastAPI**, **Qdrant**, **Sentence Transformers**, and the **Google Gemini API** to retrieve relevant policy passages and generate evidence-grounded answers.

> **Project status:** Core RAG implementation has been developed and tested locally. The repository includes ingestion, embedding generation, vector indexing, semantic retrieval, and a FastAPI question-answering service. Formal evaluation, scalability experiments, and some deployment and reliability requirements remain in progress. Only verified results are reported.

---

## 1. Project Objectives

- Ingest and preprocess insurance policy PDF documents.
- Extract text and divide documents into manageable chunks.
- Generate semantic embeddings using an open-source embedding model.
- Store document vectors and metadata in Qdrant.
- Retrieve relevant passages for user questions.
- Generate evidence-grounded answers using Google Gemini.
- Return source references and response latency through a REST API.
- Abstain when sufficient supporting evidence is unavailable.
- Evaluate retrieval quality, answer quality, latency, and scalability.
- Monitor application performance and investigate reliability.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| API framework | FastAPI |
| API server | Uvicorn |
| Vector database | Qdrant |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| LLM | Google Gemini API |
| LLM SDK | `google-genai` |
| PDF extraction | pypdf |
| OCR | Tesseract, pytesseract, pdf2image |
| RAG evaluation | Ragas (planned) |
| Containerization | Docker, Docker Compose |
| Monitoring | Prometheus, Grafana |
| Centralized logging | Loki |
| Load testing | Locust or k6 (planned) |

## 3. Dataset

The project uses five insurance policy-wording PDFs obtained from UBL Insurers:

1. Domestic Air Travel Policy Wording
2. Home Insurance Policy Wording
3. Motor Insurance Policy Wording
4. Personal Accident Insurance Policy Wording
5. Policy Wording Schedule / Ex-countries

Source: https://ublinsurers.com/media/policy-wordings

### Dataset processing

The current recorded ingestion results are:

| Document | Chunks generated |
|---|---:|
| Domestic Air Travel | 67 |
| Home Insurance | 73 |
| Motor Insurance | 39 |
| Personal Accident | 21 |
| Policy Wording Schedule | 123 |
| **Total** | **323** |

**Embedding configuration:**
- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector dimension: 384
- Qdrant collection: `insurance_policies`
- Previously recorded chunking configuration: 512 characters with 50 characters overlap.

The policy documents should not be redistributed publicly without permission from their copyright owner. Keep the original PDFs out of the public repository unless redistribution is authorized.

## 4. System Architecture

### 4.1 Offline ingestion pipeline

```text
Insurance Policy PDFs
        |
        v
PDF Text Extraction / OCR
        |
        v
Text Cleaning and Preprocessing
        |
        v
Document Chunking
        |
        v
Sentence Transformer Embeddings
        |
        v
Qdrant Vector Database
Collection: insurance_policies
```

### 4.2 Online question-answering pipeline

```text
User Question
      |
      v
FastAPI POST /ask
      |
      v
Question Embedding
      |
      v
Qdrant Similarity Search
      |
      v
Top-k Relevant Passages
      |
      v
Context and Source Preparation
      |
      v
Google Gemini API
      |
      v
Generated Answer
      |
      v
Answer + Sources + Latency
```

The API uses a retrieval-score threshold as a basic abstention mechanism. This threshold is heuristic and requires calibration using a manually verified evaluation dataset.

## 5. Repository Structure

```text
Insurance-RAGOps/
│
├── api/
│   └── main.py
│
├── ingestion/
│   ├── extract.py
│   ├── chunk.py
│   ├── embed.py
│   ├── store.py
│   └── search.py
│
├── data/
│   ├── policies/
│   ├── extracted/
│   ├── chunks/
│   └── embedded/
│
├── evaluation/
│   ├── evaluate.py
│   └── questions.json
│
├── load_testing/
│
├── monitoring/
│   ├── prometheus/
│   ├── grafana/
│   ├── loki/
│   └── promtail/
│
├── grafana/
│
├── Dockerfile
├── docker-compose.yml
├── docker-compose.monitoring.yml
├── requirements.txt
├── .gitignore
└── README.md
```

The directory structure may evolve as additional evaluation, deployment, and testing components are implemented.

## 6. Installation and Deployment

### 6.1 Prerequisites

- Python 3.12
- Docker Desktop
- Tesseract OCR
- Poppler utilities for PDF-to-image conversion, where required
- Google Gemini API key

### 6.2 Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Insurance-RAGOps
```

### 6.3 Create a virtual environment

Windows PowerShell:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
```

### 6.4 Install dependencies

```powershell
pip install -r requirements.txt
pip install sentence-transformers google-genai pytesseract pdf2image pillow
```

### 6.5 Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_available_gemini_model
```

Use a valid model name supported by your Google AI Studio/API account.

**Security:** Never commit `.env`, API keys, credentials, or private configuration to GitHub.

### 6.6 Start Qdrant

If Qdrant is not already running:

```powershell
docker run -d --name insurance-qdrant `
  -p 6333:6333 -p 6334:6334 `
  -v qdrant_storage:/qdrant/storage `
  qdrant/qdrant
```

If the container already exists:

```powershell
docker start insurance-qdrant
```

Local Qdrant dashboard:

http://localhost:6333/dashboard

### 6.7 Run ingestion

Run the ingestion components from the project root:

```powershell
python ingestion\extract.py
python ingestion\chunk.py
python ingestion\embed.py
python ingestion\store.py
```

Run semantic retrieval:

```powershell
python ingestion\search.py
```

The ingestion process extracts policy text, generates chunks, creates embeddings, and stores vectors in Qdrant.

### 6.8 Run the FastAPI application

```powershell
uvicorn api.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

## 7. API Documentation

The application exposes REST endpoints through FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Basic API health response |
| POST | `/ask` | Ask a question about indexed insurance policies |

### Example request

```json
{
  "question": "What does motor insurance cover?"
}
```

### Example API call

```powershell
$body = @{
    question = "What does motor insurance cover?"
} | ConvertTo-Json

Invoke-RestMethod `
  -Uri "http://localhost:8000/ask" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

The response is designed to include:
- User question
- Generated answer
- Retrieved source document and chunk references
- Similarity scores
- Request latency

Interactive API documentation is available at `/docs`.

## 8. RAG Evaluation

**Status: Pending formal evaluation.**

The evaluation framework will measure answer quality, retrieval quality, and response latency.

### 8.1 Evaluation dataset

At least 50 manually verified questions are required.

| Question category | Minimum |
|---|---:|
| Simple factual | 15 |
| Complex and conditional | 10 |
| Cross-document reasoning | 10 |
| Exclusions and limitations | 5 |
| Unanswerable | 5 |
| Irrelevant | 5 |
| **Total** | **50** |

Each answer should have a verified reference answer and supporting source document or passage.

Unanswerable and irrelevant questions will be evaluated separately to measure correct abstention.

### 8.2 Evaluation metrics

| Metric | Purpose |
|---|---|
| Answer Relevancy | Measures whether the answer addresses the question |
| Faithfulness | Measures whether generated claims are supported by retrieved context |
| Context Precision | Measures whether relevant passages rank above irrelevant passages |
| Context Recall | Measures whether the retrieved context contains the required evidence |
| Answer Correctness | Measures accuracy against the reference answer |
| Latency | Measures response generation time |

Ragas or an equivalent evaluation framework will be used.

### 8.3 Experimental evaluation

The following parameters are planned for comparison:

| Parameter | Candidate values |
|---|---|
| Chunk size | 256, 512, 1,024 |
| Chunk overlap | 0%, 10%, 20% |
| Retrieval top-k | 3, 5, 10 |

Each experiment will record:
- Faithfulness
- Answer relevancy
- Context precision
- Context recall
- Answer correctness
- Average latency
- Resource consumption and cost, where measurable

Actual results will be reported after running the experiments. No illustrative values will be presented as measured results.

## 9. Load Testing and Scalability

**Status:  formal load testing.**

Locust, k6, or an equivalent tool will be used to test API performance.

### 9.1 Required workload scenarios

| Scenario | Concurrent users |
|---|---:|
| Baseline | 1 |
| Light | 10 |
| Moderate | 25 |
| High | 50 |
| Peak | 100 |

### 9.2 Replica comparison

The planned experiments compare:

- 1 service replica
- 2 service replicas
- 4 service replicas

### 9.3 Performance metrics

The following measurements will be collected:

- Throughput (requests per second)
- Average response latency
- P95 response latency
- Error rate
- CPU utilization
- Memory utilization
- System bottlenecks

Infrastructure tests using a simulated LLM will be reported separately from real end-to-end RAG tests. External LLM rate limits will also be documented.

## 10. Reliability and Fault-Tolerance Testing

The following failure scenarios will be investigated:

| Failure scenario | Expected behavior |
|---|---|
| Embedding replica fails | Requests should be routed to an available replica |
| Qdrant node fails | Retrieval should continue where replication and consistency permit |
| LLM API unavailable | Bounded retries and graceful error response |
| Invalid document uploaded | Log the failure without crashing ingestion |
| Duplicate document uploaded | Prevent duplicate indexing |
| High concurrent load | Load balancing or controlled backpressure |
| Relevant context unavailable | Abstain rather than generate unsupported answers |

Test outcomes and observed limitations will be documented in the technical report.

## 11. Monitoring and Centralized Logging

**Status: Monitoring infrastructure created; complete API integration and dashboard verification done.**

The planned monitoring stack includes:

| Tool | Purpose |
|---|---|
| Prometheus | Metrics collection |
| Grafana | Dashboard visualization |
| Loki | Centralized log storage |
| Promtail | Log collection |
| cAdvisor | Container resource monitoring |

Planned monitoring metrics include:
- API request rate
- Request latency
- Error rate
- CPU and memory utilization
- Embedding and retrieval timings
- LLM generation latency
- Token usage, where available
- Qdrant collection statistics

### Monitoring URLs

For local development:

- Grafana: http://localhost:3000
- Prometheus: http://localhost:9090
- Loki: http://localhost:3100
- Qdrant: http://localhost:6333/dashboard

These are local addresses, not publicly accessible live URLs. A public monitoring URL will be added only after deployment and external accessibility have been verified.

## 12. Technical Report

The final technical report will document:

1. Project objectives and problem statement.
2. System architecture and component design.
3. Dataset and preprocessing methodology.
4. Embedding and vector database configuration.
5. RAG evaluation methodology and measured results.
6. Chunking and retrieval experiments.
7. Load testing and scalability observations.
8. Reliability and fault-tolerance experiments.
9. Performance bottlenecks and resource consumption.
10. Limitations and proposed improvements.

The report will distinguish completed implementation from pending experiments.

## 13. Security and Repository Hygiene

Before pushing the project to GitHub, ensure `.gitignore` includes:

```gitignore
.env
.venv/
venv/
__pycache__/
*.pyc
*.log
data/policies/
data/extracted/
data/chunks/
data/embedded/
```

Do not commit:
- Gemini API keys
- Passwords or credentials
- Private policy documents without redistribution permission
- Virtual environments
- Unnecessary generated artifacts

If a secret has previously been exposed, revoke it and generate a replacement.

## 14. Current Implementation Status

| Component | Status |
|---|---|
| Policy PDF extraction | Completed for the current dataset |
| Text chunking | 323 chunks generated |
| Embedding generation | 323 vectors, 384 dimensions |
| Qdrant indexing | 323 points previously verified |
| Semantic retrieval | Tested |
| FastAPI health endpoint | Previously verified with HTTP 200 |
| FastAPI question endpoint | Previously verified with HTTP 200 |
| Source references | Implemented in the API response design |
| Abstention mechanism | Basic heuristic implemented |
| Formal RAG evaluation | done |
| 50-question evaluation dataset | done |
| Configuration experiments | done |
| Docker Compose deployment | Configuration created; deployment verification done |
| Prometheus/Grafana/Loki | Monitoring setup created; full integration done |
| Load testing | done |
| Reliability testing | done |
| Technical report | To be finalized with actual measurements |
| Live demonstration | done |

*Status reflects the latest recorded project information and should be updated after verification.*

## 15. Limitations and Future Improvements

Current and planned improvements include:

- Calibrate the retrieval-score threshold using labelled evaluation questions.
- Improve OCR handling for scanned policy documents.
- Evaluate different chunk sizes and overlap settings.
- Compare embedding models and retrieval strategies.
- Add reranking where beneficial.
- Improve API error handling and retry behavior.
- Configure horizontal scaling and health checks.
- Integrate complete monitoring and alerting.
- Perform systematic load and fault-tolerance tests.
- Measure real LLM API cost and rate-limit behavior.

## 16. References

- UBL Insurers Policy Wordings: https://ublinsurers.com/media/policy-wordings
- FastAPI: https://fastapi.tiangolo.com/
- Qdrant: https://qdrant.tech/documentation/
- Sentence Transformers: https://www.sbert.net/
- Google Gemini API: https://ai.google.dev/gemini-api/docs
- Ragas: https://docs.ragas.io/
- Prometheus: https://prometheus.io/docs/
- Grafana: https://grafana.com/docs/
- Locust: https://docs.locust.io/

---

**Maintainer:** Arooj  
**Course:** Machine Learning Operations (MLOps)  
**Assignment:** Assignment 03 — Building a Scalable RAG System with RAGOps

