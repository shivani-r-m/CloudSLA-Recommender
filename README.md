# CloudSLA Recommender — Enterprise Cloud SLA Intelligence Platform

> **Hybrid NLP Constraint Extraction + Retrieval-Augmented Generation (RAG) + TOPSIS Multi-Criteria Decision Engine for Cloud Service Provider Selection**

## Overview
Selecting an optimal Cloud Service Provider (CSP) requires evaluating dense Service Level Agreement (SLA) documents across quantitative guarantees (Uptime %, RTO, RPO, Support Latency, Penalty Credits, Global Regions) and compliance standards (HIPAA, GDPR, PCI-DSS, SOC2, ISO 27001, FedRAMP).

**CloudSLA Recommender** unifies four core modules:
1. **AI Workload & SLA Recommendation:** Parses natural-language requirements, enforces hard SLA/compliance constraints, and ranks providers via **TOPSIS** (55% TOPSIS + 25% Semantic RAG + 20% Compliance Fit) with Groq LLaMA 3.1 architectural explanations.
2. **Normalized Multi-Cloud SLA Matrix:** Side-by-side benchmark across **AWS**, **Microsoft Azure**, **Google Cloud (GCP)**, **Oracle Cloud (OCI)**, and **IBM Cloud** with live metric updates from uploaded SLA files.
3. **Grounded RAG Contract Q&A:** Vector-backed Q&A over indexed SLA clauses with exact document filename and page-number citations.
4. **Live SLA Document Ingestion:** Upload .pdf, .txt, or .md SLA documents from your laptop to extract clauses via PyMuPDF, persist embeddings in ChromaDB (./chroma_db), and auto-update provider SLA metrics.

## Mathematical Formulation (TOPSIS)
- **Vector Normalization:** {ij} = x_{ij} / \sqrt{\sum_{k=1}^m x_{kj}^2}$
- **Weighted Matrix:** {ij} = w_j \cdot r_{ij}$
- **Ideal Best (^+$) & Worst (^-$):** Maximizes benefit criteria (Uptime, Penalty Credit, Regions) and minimizes cost criteria (RTO, RPO, Support Response).
- **Relative Closeness:**  = S_i^- / (S_i^+ + S_i^-)$

## Quick Start
`powershell
git clone [https://github.com/shivani-r-m/CloudSLA-Recommender.git](https://github.com/shivani-r-m/CloudSLA-Recommender.git)
cd CloudSLA-Recommender
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install fastapi uvicorn[standard] chromadb pymupdf numpy pydantic groq python-dotenv python-multipart
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000
`
Open http://127.0.0.1:8000 (Dashboard) or http://127.0.0.1:8000/docs (Swagger REST API).

## REST API Endpoints
- GET / — Enterprise single-page dashboard
- GET /api/stats — Indexed vector chunk count and active document registry
- GET /api/providers — Normalized multi-cloud SLA benchmark matrix
- POST /api/query — NLP constraint extraction + TOPSIS + RAG ranking
- POST /api/ask — Grounded RAG Q&A with page citations
- POST /api/upload — Ingest .pdf/.txt/.md SLA files & extract live metrics
- POST /api/reset — Reset knowledge base to baseline SLAs
