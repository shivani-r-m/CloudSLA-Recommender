# CloudSLA Recommender — Enterprise Cloud SLA Intelligence Platform

> **Hybrid NLP Constraint Extraction + Retrieval-Augmented Generation (RAG) + TOPSIS Multi-Criteria Decision Engine for Cloud Service Provider Selection**

---

## 1. Overview

Selecting an optimal Cloud Service Provider (CSP) requires evaluating dense Service Level Agreement (SLA) documents across quantitative guarantees (Uptime %, RTO, RPO, Support Latency, Penalty Credits, Global Regions) and regulatory compliance standards (HIPAA, GDPR, PCI-DSS, SOC2, ISO 27001, FedRAMP).

**CloudSLA Recommender** unifies four core modules in an enterprise single-page console:

1. **AI Workload & SLA Recommendation:** Parses natural-language workload descriptions, enforces hard SLA/compliance constraints, and ranks providers via **TOPSIS** (`55% TOPSIS + 25% Semantic RAG + 20% Compliance Fit`) with Groq LLaMA 3.1 architectural explanations.
2. **Normalized Multi-Cloud SLA Matrix:** Side-by-side benchmark comparing **AWS**, **Microsoft Azure**, **Google Cloud (GCP)**, **Oracle Cloud (OCI)**, and **IBM Cloud**, dynamically updated when new SLA files are ingested.
3. **Grounded RAG Contract Q&A:** Vector-backed Q&A over indexed SLA clauses with provider-level filtering and exact document filename and page-number citations.
4. **Live SLA Document Ingestion:** Upload `.pdf`, `.txt`, or `.md` SLA documents from your laptop to extract clauses via PyMuPDF, persist embeddings in ChromaDB (`./chroma_db`), and auto-update provider SLA metrics.

---

## 2. System Architecture

```text
+------------------------------------------------------------------------------+
|                 Enterprise Left-Sidebar Web Console (HTML/JS/CSS)            |
|  [1. AI Recommendation]  [2. SLA Matrix]  [3. RAG Chat]  [4. Upload SLA]     |
+---------------------------------------+--------------------------------------+
                                        | REST / JSON & Multipart Form-Data
                                        v
+------------------------------------------------------------------------------+
|                         FastAPI Application Server                           |
|                                                                              |
|  +----------------------+   +----------------------+   +------------------+  |
|  |  NLP & Metric Parser |   |  TOPSIS MCDA Engine  |   | RAG Orchestrator |  |
|  |  - Uptime / RTO / RPO|   |  - Vector Norm       |   | - Top-K Query    |  |
|  |  - Penalty / Tags    |   |  - Ideal Solutions   |   | - Page Citations |  |
|  +----------+-----------+   +----------+-----------+   +--------+---------+  |
+-------------+--------------------------+------------------------+------------+
              |                          |                        |
              v                          v                        v
+--------------------------+  +---------------------+  +-----------------------+
|  PyMuPDF Document Loader |  |  Dynamic CSP Store  |  |  ChromaDB Persistent  |
|  (.pdf / .txt / .md)     |  |  (AWS, Azure, GCP,  |  |  Vector Store         |
|                          |  |   Oracle, IBM)      |  |  (./chroma_db)        |
+--------------------------+  +---------------------+  +-----------+-----------+
                                                                   |
                                                                   v
                                                       +-----------------------+
                                                       |  Groq Inference API   |
                                                       |  (llama-3.1-8b-instant|
                                                       |   with 2.5s fallback) |
                                                       +-----------------------+
```

---

## 3. Mathematical Formulation (TOPSIS + Hybrid Scoring)

Given $m = 5$ cloud providers and $n = 6$ quantitative SLA criteria:

1. **Vector Normalization:**

$$r_{ij} = \frac{x_{ij}}{\sqrt{\sum_{k=1}^{m} x_{kj}^2}}$$

2. **Weighted Normalized Decision Matrix:**

$$v_{ij} = w_j \cdot r_{ij}, \quad \sum_{j=1}^{n} w_j = 1$$

3. **Ideal Best ($A^+$) and Ideal Worst ($A^-$) Solutions:**
   * **Benefit Criteria** *(Uptime %, Penalty Credit %, Global Regions)*: $v_j^+ = \max_i v_{ij}$ and $v_j^- = \min_i v_{ij}$
   * **Cost Criteria** *(RTO, RPO, Support Response Time)*: $v_j^+ = \min_i v_{ij}$ and $v_j^- = \max_i v_{ij}$

4. **Euclidean Separation & Relative Closeness ($C_i$):**

$$S_i^+ = \sqrt{\sum_{j=1}^{n} (v_{ij} - v_j^+)^2}, \quad S_i^- = \sqrt{\sum_{j=1}^{n} (v_{ij} - v_j^-)^2}, \quad C_i = \frac{S_i^-}{S_i^+ + S_i^-}$$

5. **Hybrid Composite Score:**

$$\text{Score}_i = 100 \times \gamma_i \times \left(0.55\,C_i + 0.25\,S_{\text{semantic}, i} + 0.20\,S_{\text{compliance}, i}\right)$$

where $\gamma_i = 1.0$ when all extracted hard constraints (`target_uptime`, `max_rto`, and required compliance certifications) are satisfied, and $\gamma_i = 0.72$ otherwise.

---

## 4. Project Structure

```text
CloudSLA-Recommender/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   └── main.py              # FastAPI backend, TOPSIS engine, RAG pipeline & UI
│   └── chroma_db/               # Local persistent ChromaDB storage (git-ignored)
├── .env                         # API keys (GROQ_API_KEY) — git-ignored
├── .gitignore
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## 5. Step-by-Step Installation & Run Commands

### Step 1: Clone the Repository
```powershell
git clone [https://github.com/shivani-r-m/CloudSLA-Recommender.git](https://github.com/shivani-r-m/CloudSLA-Recommender.git)
cd CloudSLA-Recommender
```

### Step 2: Create & Activate Virtual Environment (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Required Dependencies
```powershell
pip install fastapi uvicorn[standard] chromadb pymupdf numpy pydantic groq python-dotenv python-multipart
```

### Step 4: Configure Environment Variables (Optional)
Create a `.env` file in the project root to enable Groq LLaMA 3.1 architectural summaries (if omitted, the system automatically falls back to deterministic grounded summaries):
```powershell
Set-Content -Path .env -Value "GROQ_API_KEY=your_groq_api_key_here" -Encoding UTF8
```

### Step 5: Start the FastAPI Server
```powershell
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open in your browser:
* **Enterprise Web Console:** `http://127.0.0.1:8000`
* **Interactive Swagger API Docs:** `http://127.0.0.1:8000/docs`

---

## 6. REST API Reference & Test Commands

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the single-page enterprise dashboard UI |
| `GET` | `/api/stats` | Returns active provider count, indexed vector chunks, and uploaded document registry |
| `GET` | `/api/providers` | Returns current normalized SLA metrics across all 5 cloud providers |
| `POST` | `/api/query` | Runs NLP constraint extraction, RAG similarity, and TOPSIS multi-criteria ranking |
| `POST` | `/api/ask` | Executes grounded RAG Q&A with exact document & page citations |
| `POST` | `/api/upload` | Ingests `.pdf`, `.txt`, or `.md` SLA file into ChromaDB & extracts live SLA metrics |
| `POST` | `/api/reset` | Clears custom uploaded documents and restores baseline SLA benchmarks |

### PowerShell API Verification Commands
```powershell
# 1. Check Knowledge Base Stats
Invoke-RestMethod -Uri "[http://127.0.0.1:8000/api/stats](http://127.0.0.1:8000/api/stats)" -Method Get

# 2. Run TOPSIS + RAG Workload Recommendation
$body = @{
  query = "Healthcare EHR workload requiring 99.99% uptime, RTO under 2 hours, HIPAA and GDPR"
  weights = @{ uptime = 2.2; rto = 2.0; rpo = 1.8; support = 1.5; penalty = 1.0; regions = 1.0 }
} | ConvertTo-Json
Invoke-RestMethod -Uri "[http://127.0.0.1:8000/api/query](http://127.0.0.1:8000/api/query)" -Method Post -ContentType "application/json" -Body $body

# 3. Query Grounded SLA Contract Q&A
$askBody = @{ question = "What is Azure uptime SLA and penalty service credit?"; provider = "ALL" } | ConvertTo-Json
Invoke-RestMethod -Uri "[http://127.0.0.1:8000/api/ask](http://127.0.0.1:8000/api/ask)" -Method Post -ContentType "application/json" -Body $askBody
```

---

## 7. Cleanup & Git Workflow Commands

```powershell
# Stop running Uvicorn/Python processes, deactivate venv, and remove venv folder
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force
deactivate
Remove-Item -Recurse -Force venv

# Stage, commit, and push updates to GitHub
git add .
git commit -m "Update CloudSLA Recommender"
git push origin main
```
