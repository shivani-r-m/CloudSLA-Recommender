import os, re, json
import numpy as np
import pymupdf
import chromadb
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="CloudSLA Enterprise Recommender")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY", ""), timeout=2.5) if os.getenv("GROQ_API_KEY") else None

# Persistent ChromaDB on disk so uploaded SLAs survive restarts
import hashlib

class FastSemanticEmbedding(chromadb.EmbeddingFunction):
    def __call__(self, input: list[str]) -> list[list[float]]:
        vectors = []
        for text in input:
            vec = [0.0] * 128
            tokens = re.findall(r"[a-z0-9\.\-]+", text.lower())
            for tok in tokens:
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                vec[h % 128] += 1.0
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            vectors.append([x / norm for x in vec])
        return vectors

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="sla_fast_kb",
    embedding_function=FastSemanticEmbedding()
)

DEFAULT_PROVIDERS = {
    "AWS": {"full_name": "Amazon Web Services", "uptime": 99.99, "rto": 4.0, "rpo": 1.0, "support": 60, "penalty": 30, "regions": 33, "compliance": ["SOC2", "ISO27001", "PCI-DSS", "HIPAA", "GDPR", "FedRAMP"]},
    "Azure": {"full_name": "Microsoft Azure", "uptime": 99.995, "rto": 1.0, "rpo": 0.5, "support": 15, "penalty": 100, "regions": 60, "compliance": ["SOC2", "ISO27001", "PCI-DSS", "HIPAA", "GDPR", "FedRAMP"]},
    "GCP": {"full_name": "Google Cloud Platform", "uptime": 99.99, "rto": 2.0, "rpo": 1.0, "support": 60, "penalty": 50, "regions": 40, "compliance": ["SOC2", "ISO27001", "PCI-DSS", "HIPAA", "GDPR", "FedRAMP"]},
    "Oracle": {"full_name": "Oracle Cloud (OCI)", "uptime": 99.95, "rto": 4.0, "rpo": 2.0, "support": 60, "penalty": 25, "regions": 48, "compliance": ["SOC2", "ISO27001", "PCI-DSS", "HIPAA", "GDPR"]},
    "IBM": {"full_name": "IBM Cloud", "uptime": 99.90, "rto": 8.0, "rpo": 4.0, "support": 120, "penalty": 20, "regions": 18, "compliance": ["SOC2", "ISO27001", "HIPAA", "GDPR", "FedRAMP"]},
}

PROVIDERS = json.loads(json.dumps(DEFAULT_PROVIDERS))

SEED_CHUNKS = [
    ("AWS", "Baseline_AWS_SLA.txt", 1, "AWS EC2 and S3 guarantee 99.99% monthly uptime percentage with 10% to 30% service credits if uptime falls below 99.99%. Supports 33 geographic regions, 4h RTO, 1h RPO, 60m support response, and HIPAA, PCI-DSS, SOC2, GDPR."),
    ("Azure", "Baseline_Azure_SLA.txt", 1, "Microsoft Azure Virtual Machines and SQL guarantee up to 99.995% uptime with up to 100% SLA penalty service credits, 15-minute enterprise support response, 1h RTO, 0.5h RPO, and 60+ global regions."),
    ("GCP", "Baseline_GCP_SLA.txt", 1, "Google Cloud Platform Compute Engine guarantees 99.99% monthly uptime over private global fiber network with up to 50% service credits, 2h RTO, 1h RPO, 40 regions, and ISO 27001 / HIPAA / PCI-DSS compliance."),
    ("Oracle", "Baseline_Oracle_SLA.txt", 1, "Oracle Cloud Infrastructure Autonomous Database guarantees 99.95% uptime with 25% service credits, 4h RTO, 2h RPO, and 48 regions including Mumbai and Hyderabad in India."),
    ("IBM", "Baseline_IBM_SLA.txt", 1, "IBM Cloud guarantees 99.9% monthly uptime tailored for regulated banking and financial workloads with confidential computing, 20% service credits, 8h RTO, 4h RPO, and ISO 27001 / HIPAA compliance."),
]

def seed_if_empty():
    if collection.count() == 0:
        collection.add(
            documents=[c[3] for c in SEED_CHUNKS],
            metadatas=[{"provider": c[0], "source": c[1], "page": c[2], "type": "baseline"} for c in SEED_CHUNKS],
            ids=[f"seed_{i}" for i in range(len(SEED_CHUNKS))]
        )

seed_if_empty()

class QueryRequest(BaseModel):
    query: str
    weights: dict = {"uptime": 1.5, "rto": 1.2, "rpo": 1.0, "support": 1.0, "penalty": 1.0, "regions": 1.0}

class AskRequest(BaseModel):
    question: str
    provider: str = "ALL"

def extract_metrics_from_document(text: str, current_metrics: dict):
    """Extracts real SLA parameters from uploaded document text to update provider metrics dynamically."""
    updated = dict(current_metrics)
    t_upper = text.upper()

    # Extract highest uptime percentage mentioned (e.g., 99.99%, 99.995%)
    uptimes = [float(m) for m in re.findall(r"(99\.\d{1,3})\s*%", text)]
    if uptimes:
        updated["uptime"] = max(uptimes)

    # Extract RTO / RPO in hours
    rto_m = re.search(r"RTO[^\d]{0,15}(\d+(?:\.\d+)?)\s*(?:HR|HOUR|H\b)", t_upper)
    if rto_m:
        updated["rto"] = float(rto_m.group(1))
    rpo_m = re.search(r"RPO[^\d]{0,15}(\d+(?:\.\d+)?)\s*(?:HR|HOUR|H\b)", t_upper)
    if rpo_m:
        updated["rpo"] = float(rpo_m.group(1))

    # Extract max service/penalty credit percentage
    credit_matches = [int(m) for m in re.findall(r"(\d{2,3})\s*%\s*(?:SERVICE\s+CREDIT|CREDIT|PENALTY)", t_upper)]
    if credit_matches:
        updated["penalty"] = min(100, max(credit_matches))

    # Extract compliance standards found in document
    known_tags = ["SOC2", "ISO27001", "PCI-DSS", "HIPAA", "GDPR", "FEDRAMP"]
    found = [tag for tag in known_tags if tag in t_upper or tag.replace("-", " ") in t_upper or tag.replace("27001", " 27001") in t_upper]
    if found:
        updated["compliance"] = sorted(list(set(updated["compliance"] + found)))

    return updated

def extract_nlp_constraints(query: str):
    q_upper = query.upper()
    uptime_match = re.search(r"(99\.\d+)\s*%", query)
    rto_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:HR|HOUR|H\b)", q_upper)
    known_tags = ["HIPAA", "GDPR", "PCI-DSS", "SOC2", "ISO27001", "FEDRAMP"]
    found_tags = [t for t in known_tags if t in q_upper or t.replace("-", " ") in q_upper]
    return {
        "target_uptime": float(uptime_match.group(1)) if uptime_match else None,
        "max_rto": float(rto_match.group(1)) if rto_match else None,
        "required_compliance": found_tags
    }

def compute_topsis(weights: dict):
    names = list(PROVIDERS.keys())
    raw = np.array([[
        PROVIDERS[p]["uptime"], PROVIDERS[p]["rto"], PROVIDERS[p]["rpo"],
        PROVIDERS[p]["support"], PROVIDERS[p]["penalty"], PROVIDERS[p]["regions"]
    ] for p in names], dtype=float)
    norm = raw / np.linalg.norm(raw, axis=0)
    w = np.array([
        weights.get("uptime", 1.0), weights.get("rto", 1.0), weights.get("rpo", 1.0),
        weights.get("support", 1.0), weights.get("penalty", 1.0), weights.get("regions", 1.0)
    ], dtype=float)
    w = w / np.sum(w)
    weighted = norm * w
    ideal_best = np.array([weighted[:,0].max(), weighted[:,1].min(), weighted[:,2].min(), weighted[:,3].min(), weighted[:,4].max(), weighted[:,5].max()])
    ideal_worst = np.array([weighted[:,0].min(), weighted[:,1].max(), weighted[:,2].max(), weighted[:,3].max(), weighted[:,4].min(), weighted[:,5].min()])
    dist_best = np.linalg.norm(weighted - ideal_best, axis=1)
    dist_worst = np.linalg.norm(weighted - ideal_worst, axis=1)
    scores = dist_worst / (dist_best + dist_worst + 1e-9)
    return dict(zip(names, scores))

@app.get("/api/stats")
def get_stats():
    all_meta = collection.get(include=["metadatas"])["metadatas"] or []
    registry = {}
    for m in all_meta:
        key = (m.get("source", "Unknown"), m.get("provider", "Unknown"))
        if m.get("type") == "baseline":
            continue
        if key not in registry:
            registry[key] = {"filename": key[0], "provider": key[1], "pages": set(), "chunks": 0, "type": m.get("type", "uploaded")}
        registry[key]["pages"].add(m.get("page", 1))
        registry[key]["chunks"] += 1
    files = [{"filename": v["filename"], "provider": v["provider"], "pages": len(v["pages"]), "chunks": v["chunks"], "type": v["type"]} for v in registry.values()]
    files.reverse()
    return {"providers": len(PROVIDERS), "chunks_indexed": collection.count(), "files": files}

@app.get("/api/providers")
def get_providers():
    return PROVIDERS

@app.post("/api/reset")
def reset_kb():
    global PROVIDERS
    all_ids = collection.get()["ids"]
    if all_ids:
        collection.delete(ids=all_ids)
    PROVIDERS = json.loads(json.dumps(DEFAULT_PROVIDERS))
    seed_if_empty()
    return {"status": "reset", "chunks_indexed": collection.count()}

@app.post("/api/upload")
async def upload_sla(provider: str = Form(...), file: UploadFile = File(...)):
    if provider not in PROVIDERS:
        raise HTTPException(status_code=400, detail="Unsupported provider")
    raw_bytes = await file.read()
    fname = file.filename or "uploaded_sla.pdf"
    chunks, metas, ids = [], [], []
    full_text = ""
    total_pages = 1

    if fname.lower().endswith(".pdf"):
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        total_pages = len(doc)
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            full_text += "\n" + text
            for i in range(0, len(text), 450):
                chunk = text[i:i+500].strip()
                if len(chunk) > 35:
                    chunks.append(chunk)
                    metas.append({"provider": provider, "source": fname, "page": page_num, "type": "uploaded"})
                    ids.append(f"{provider}_{fname}_p{page_num}_{i}_{collection.count() + len(chunks)}")
    else:
        text = raw_bytes.decode("utf-8", errors="ignore").strip()
        full_text = text
        for i in range(0, len(text), 450):
            chunk = text[i:i+500].strip()
            if len(chunk) > 35:
                chunks.append(chunk)
                metas.append({"provider": provider, "source": fname, "page": 1, "type": "uploaded"})
                ids.append(f"{provider}_{fname}_p1_{i}_{collection.count() + len(chunks)}")

    if not chunks:
        raise HTTPException(status_code=400, detail="Could not extract readable text from file. Ensure it is not a scanned image-only PDF.")

    collection.add(documents=chunks, metadatas=metas, ids=ids)
    PROVIDERS[provider] = extract_metrics_from_document(full_text, PROVIDERS[provider])

    return {
        "status": "ingested",
        "provider": provider,
        "filename": fname,
        "pages": total_pages,
        "chunks_created": len(chunks),
        "total_chunks": collection.count(),
        "extracted_metrics": PROVIDERS[provider]
    }

@app.post("/api/query")
def recommend(req: QueryRequest):
    constraints = extract_nlp_constraints(req.query)
    topsis_scores = compute_topsis(req.weights)
    results = []
    n_total = max(1, min(15, collection.count()))
    batch_res = collection.query(query_texts=[req.query], n_results=n_total)
    prov_best_dist = {}
    if batch_res["metadatas"] and batch_res["distances"]:
        for meta, dist in zip(batch_res["metadatas"][0], batch_res["distances"][0]):
            pr = meta.get("provider")
            if pr not in prov_best_dist or dist < prov_best_dist[pr]:
                prov_best_dist[pr] = dist

    for p, metrics in PROVIDERS.items():
        best_dist = prov_best_dist.get(p, 1.1)
        sem_score = max(0.05, min(0.99, 1.0 - (best_dist / 2.2)))

        req_tags = constraints["required_compliance"]
        matched_tags = [t for t in req_tags if t in metrics["compliance"]]
        comp_score = (len(matched_tags) / len(req_tags)) if req_tags else 1.0
        sla_meets_uptime = (not constraints["target_uptime"]) or (metrics["uptime"] >= constraints["target_uptime"])
        sla_meets_rto = (not constraints["max_rto"]) or (metrics["rto"] <= constraints["max_rto"])
        constraint_bonus = 1.0 if (sla_meets_uptime and sla_meets_rto and comp_score == 1.0) else 0.72

        raw_composite = (0.55 * topsis_scores[p] + 0.25 * sem_score + 0.20 * comp_score) * constraint_bonus
        final_score = round(raw_composite * 100, 1)

        results.append({
            "provider": p,
            "full_name": metrics["full_name"],
            "final_score": final_score,
            "topsis_score": round(topsis_scores[p] * 100, 1),
            "semantic_score": round(sem_score * 100, 1),
            "compliance_score": round(comp_score * 100, 1),
            "meets_all": bool(sla_meets_uptime and sla_meets_rto and comp_score == 1.0),
            "metrics": metrics
        })
    results.sort(key=lambda x: x["final_score"], reverse=True)

    top, runner = results[0], results[1]
    explanation = (
        f"{top['full_name']} ({top['provider']}) ranks #1 with a composite score of {top['final_score']}/100 "
        f"(TOPSIS: {top['topsis_score']}%, Semantic Match: {top['semantic_score']}%). "
        f"It delivers {top['metrics']['uptime']}% guaranteed uptime, {top['metrics']['rto']}h RTO, and up to {top['metrics']['penalty']}% penalty credits, "
        f"outperforming runner-up {runner['provider']} ({runner['final_score']}/100) under your weighted criteria."
    )
    if groq_client and "gsk_your" not in os.getenv("GROQ_API_KEY", ""):
        try:
            chat = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": f"Workload: '{req.query}'. Constraints: {constraints}. #1 Provider: {top['provider']} ({top['metrics']}). #2: {runner['provider']}. Give a sharp 3-sentence architectural justification."}],
                max_tokens=180
            )
            explanation = chat.choices[0].message.content
        except Exception:
            pass

    return {"constraints": constraints, "rankings": results, "explanation": explanation}

@app.post("/api/ask")
def rag_chat(req: AskRequest):
    where_filter = {"provider": req.provider} if req.provider != "ALL" else None
    n_res = min(4, collection.count())
    res = collection.query(query_texts=[req.question], n_results=max(1, n_res), where=where_filter)
    docs = res["documents"][0] if res["documents"] else []
    metas = res["metadatas"][0] if res["metadatas"] else []
    sources = [{"provider": m["provider"], "source": m.get("source", "SLA_Doc.pdf"), "page": m["page"], "excerpt": d} for d, m in zip(docs, metas)]

    context = "\n".join([f"[{s['provider']} - {s['source']} p.{s['page']}]: {s['excerpt']}" for s in sources])
    answer = "Grounded SLA Retrieval:\n" + "\n".join([f"• [{s['provider']} | {s['source']}, Page {s['page']}]: {s['excerpt']}" for s in sources])

    if groq_client and "gsk_your" not in os.getenv("GROQ_API_KEY", ""):
        try:
            chat = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": "You are an enterprise Cloud SLA analyst. Answer strictly from the retrieved SLA clauses and cite the exact provider, document filename, and page number."},
                    {"role": "user", "content": f"Retrieved SLA Context:\n{context}\n\nQuestion: {req.question}"}
                ],
                max_tokens=260
            )
            answer = chat.choices[0].message.content
        except Exception:
            pass

    return {"answer": answer, "sources": sources}

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"><title>CloudSLA | Enterprise Cloud SLA Intelligence</title>
  <style>
    :root { --bg:#050811; --sidebar:#090e1a; --panel:#0d1424; --border:rgba(148,163,184,0.12); --border-strong:rgba(59,130,246,0.45); --accent:#3b82f6; --text:#f8fafc; --text-sec:#cbd5e1; --muted:#64748b; }
    * { box-sizing: border-box; font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif; }
    body { background: radial-gradient(circle at 75% 0%, rgba(37,99,235,0.08), transparent 45%), var(--bg); color: var(--text); margin: 0; display: flex; min-height: 100vh; }
    .sidebar { width: 276px; background: var(--sidebar); border-right: 1px solid var(--border); padding: 24px 16px; display: flex; flex-direction: column; justify-content: space-between; flex-shrink: 0; }
    .brand { display: flex; align-items: center; gap: 12px; padding: 0 8px 20px; border-bottom: 1px solid var(--border); margin-bottom: 22px; }
    .logo { width: 38px; height: 38px; background: linear-gradient(135deg, #2563eb, #0891b2); border-radius: 10px; display: flex; align-items: center; justify-content: center; box-shadow: 0 4px 14px rgba(37,99,235,0.35); flex-shrink: 0; }
    .brand h1 { margin: 0; font-size: 17px; font-weight: 700; }
    .brand p { margin: 2px 0 0; font-size: 11px; color: var(--muted); }
    .nav-label { font-size: 10.5px; text-transform: uppercase; letter-spacing: 1px; color: var(--muted); font-weight: 700; padding: 0 12px 10px; }
    .nav-stack { display: flex; flex-direction: column; gap: 6px; }
    .tab-btn { width: 100%; text-align: left; background: transparent; color: var(--text-sec); border: 1px solid transparent; padding: 11px 14px; border-radius: 10px; cursor: pointer; font-size: 13.5px; font-weight: 500; display: flex; align-items: center; gap: 11px; transition: 0.16s; }
    .tab-btn svg { width: 17px; height: 17px; stroke: currentColor; opacity: 0.75; flex-shrink: 0; }
    .tab-btn:hover { background: rgba(30,41,59,0.55); color: #fff; }
    .tab-btn.active { background: linear-gradient(90deg, rgba(37,99,235,0.2), rgba(37,99,235,0.06)); color: #fff; font-weight: 600; border-color: var(--border-strong); box-shadow: inset 3px 0 0 #3b82f6; }
    .tab-btn.active svg { opacity: 1; stroke: #60a5fa; }
    .sidebar-footer { border-top: 1px solid var(--border); padding-top: 16px; display: flex; flex-direction: column; gap: 8px; }
    .kpi-row { display: flex; justify-content: space-between; align-items: center; background: var(--panel); border: 1px solid var(--border); padding: 9px 12px; border-radius: 8px; font-size: 12px; color: var(--text-sec); }
    .kpi-row strong { color: #fff; font-weight: 700; }
    .status-live { display: flex; align-items: center; justify-content: center; gap: 7px; background: rgba(16,185,129,0.09); color: #34d399; border: 1px solid rgba(16,185,129,0.25); padding: 8px 12px; border-radius: 8px; font-size: 12px; font-weight: 600; }
    .dot { width: 7px; height: 7px; background: #10b981; border-radius: 50%; box-shadow: 0 0 8px #10b981; }
    .workspace { flex: 1; display: flex; flex-direction: column; min-width: 0; }
    .topbar { height: 56px; border-bottom: 1px solid var(--border); padding: 0 34px; display: flex; align-items: center; justify-content: space-between; background: rgba(9,14,26,0.65); font-size: 12.5px; color: var(--muted); }
    .topbar span strong { color: var(--text-sec); }
    .api-link { color: #60a5fa; text-decoration: none; font-weight: 600; border: 1px solid rgba(59,130,246,0.3); padding: 4px 10px; border-radius: 6px; font-size: 11.5px; }
    .main { padding: 28px 34px; max-width: 1140px; width: 100%; }
    .page-header { margin-bottom: 22px; }
    .page-header h2 { margin: 0; font-size: 22px; font-weight: 700; }
    .page-header p { margin: 5px 0 0; font-size: 13.5px; color: var(--text-sec); opacity: 0.8; }
    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 22px; margin-bottom: 20px; box-shadow: 0 10px 30px rgba(0,0,0,0.25); }
    .hidden { display: none; }
    .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; align-items: center; }
    .preset-label { font-size: 12px; color: var(--muted); font-weight: 600; margin-right: 4px; }
    .preset-btn { background: #131c31; color: var(--text-sec); border: 1px solid var(--border); padding: 6px 12px; border-radius: 7px; font-size: 12px; cursor: pointer; }
    .preset-btn:hover { border-color: var(--accent); color: #fff; }
    textarea, input[type="text"], select { width: 100%; background: #060a14; color: var(--text); border: 1px solid rgba(148,163,184,0.2); border-radius: 10px; padding: 12px 14px; font-size: 14px; outline: none; }
    textarea:focus, input:focus, select:focus { border-color: var(--accent); }
    .sliders { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 14px; margin: 16px 0 18px; background: #070c18; padding: 15px; border-radius: 10px; border: 1px solid var(--border); }
    .slider-item label { display: flex; justify-content: space-between; font-size: 12px; color: var(--text-sec); margin-bottom: 7px; }
    .slider-item label span { color: #60a5fa; font-weight: 700; }
    .slider-item input { width: 100%; accent-color: var(--accent); cursor: pointer; }
    .btn-primary { background: linear-gradient(135deg, #2563eb, #1d4ed8); color: #fff; border: 1px solid rgba(96,165,250,0.3); padding: 11px 22px; border-radius: 9px; font-size: 13.5px; font-weight: 600; cursor: pointer; }
    .btn-green { background: linear-gradient(135deg, #059669, #047857); color: #fff; border: 1px solid rgba(52,211,153,0.3); padding: 11px 22px; border-radius: 9px; font-size: 13.5px; font-weight: 600; cursor: pointer; }
    .btn-danger { background: rgba(239,68,68,0.12); color: #f87171; border: 1px solid rgba(239,68,68,0.3); padding: 7px 14px; border-radius: 8px; font-size: 12px; font-weight: 600; cursor: pointer; }
    .chips { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; align-items: center; }
    .chip { background: rgba(59,130,246,0.12); border: 1px solid rgba(59,130,246,0.32); color: #93c5fd; padding: 4px 10px; border-radius: 6px; font-size: 11.5px; font-weight: 600; }
    .explain { background: linear-gradient(135deg, rgba(30,58,138,0.38), rgba(13,20,36,0.95)); border: 1px solid rgba(59,130,246,0.35); color: #e2e8f0; padding: 16px 18px; border-radius: 12px; font-size: 13.5px; margin-bottom: 16px; line-height: 1.6; }
    .rank-card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 12px; display: grid; grid-template-columns: 1fr auto; gap: 18px; align-items: center; }
    .rank-card.top-winner { border-color: rgba(59,130,246,0.55); background: linear-gradient(90deg, rgba(37,99,235,0.08), var(--panel) 45%); }
    .prov-head { display: flex; align-items: center; gap: 10px; }
    .rank-badge { background: #1e293b; color: #94a3b8; padding: 3px 9px; border-radius: 6px; font-size: 12px; font-weight: 700; }
    .top-winner .rank-badge { background: #2563eb; color: #fff; }
    .monogram { width: 28px; height: 28px; border-radius: 7px; background: #172036; border: 1px solid var(--border); display: inline-flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 800; color: #60a5fa; }
    .metric-strip { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12.5px; color: var(--text-sec); margin-top: 10px; }
    .metric-strip span strong { color: #fff; }
    .bars { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 12px; max-width: 540px; }
    .bar-wrap { font-size: 11px; color: var(--muted); }
    .bar-bg { height: 5px; background: #050811; border-radius: 99px; overflow: hidden; margin-top: 5px; }
    .bar-fill { height: 100%; background: var(--accent); border-radius: 99px; }
    .score-box { text-align: right; }
    .score { font-size: 30px; font-weight: 800; color: #34d399; line-height: 1; }
    .pass-tag { display: inline-block; margin-top: 7px; font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 5px; background: rgba(16,185,129,0.14); color: #34d399; }
    .warn-tag { display: inline-block; margin-top: 7px; font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 5px; background: rgba(245,158,11,0.14); color: #fbbf24; }
    table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
    th, td { padding: 13px 14px; text-align: left; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); background: #070c18; font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; }
    .best-cell { color: #34d399; font-weight: 700; }
    .src-box { background: #060a14; border: 1px solid var(--border); padding: 10px 13px; border-radius: 8px; font-size: 12px; color: var(--text-sec); margin-top: 8px; line-height: 1.5; }
  </style>
</head>
<body>
  <aside class="sidebar">
    <div>
      <div class="brand">
        <div class="logo">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/></svg>
        </div>
        <div>
          <h1>CloudSLA</h1>
          <p>Enterprise SLA Intelligence</p>
        </div>
      </div>

      <div class="nav-label">Platform Modules</div>
      <nav class="nav-stack">
        <button id="btn-rec" onclick="showTab('rec', 'AI Workload & SLA Recommendation')" class="tab-btn active">
          <svg viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>
          1. AI Recommendation
        </button>
        <button id="btn-cmp" onclick="showTab('cmp', 'Normalized Multi-Cloud SLA Matrix')" class="tab-btn">
          <svg viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M3 15h18M9 3v18M15 3v18"/></svg>
          2. SLA Matrix Comparison
        </button>
        <button id="btn-chat" onclick="showTab('chat', 'Grounded SLA Contract Q&A')" class="tab-btn">
          <svg viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
          3. Grounded RAG Chat
        </button>
        <button id="btn-up" onclick="showTab('up', 'Ingest Cloud Provider SLA PDF')" class="tab-btn">
          <svg viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
          4. Upload SLA File
        </button>
      </nav>
    </div>

    <div class="sidebar-footer">
      <div class="kpi-row"><span>Cloud Providers</span><strong>5 Active</strong></div>
      <div class="kpi-row"><span>Vector Chunks</span><strong id="chunkCount">5</strong></div>
      <div class="status-live"><span class="dot"></span> Persistent RAG + TOPSIS</div>
    </div>
  </aside>

  <div class="workspace">
    <div class="topbar">
      <div>Workspace / <strong id="breadcrumb">AI Workload &amp; SLA Recommendation</strong></div>
      <div style="display:flex;align-items:center;gap:14px;">
        <span>Engine: <strong>ChromaDB + TOPSIS + LLaMA 3.1</strong></span>
        <a href="/docs" target="_blank" class="api-link">REST API Docs &nearr;</a>
      </div>
    </div>

    <main class="main">
      <!-- TAB 1: RECOMMEND -->
      <div id="tab-rec" class="tab-pane">
        <div class="page-header">
          <h2>AI Workload &amp; SLA Recommendation</h2>
          <p>Hybrid NLP constraint extraction, ChromaDB semantic retrieval, and TOPSIS multi-criteria decision ranking</p>
        </div>
        <div class="card">
          <div class="presets">
            <span class="preset-label">Workload Presets:</span>
            <button class="preset-btn" onclick="applyPreset('healthcare')">Healthcare (HIPAA + 99.99%)</button>
            <button class="preset-btn" onclick="applyPreset('fintech')">FinTech Core (PCI-DSS + &le;2h RTO)</button>
            <button class="preset-btn" onclick="applyPreset('global')">Global SaaS (60 Regions + 99.995%)</button>
          </div>
          <textarea id="queryInput" rows="2" placeholder="Describe your workload SLA requirements...">Healthcare EHR workload requiring 99.99% uptime, RTO under 2 hours, HIPAA and GDPR compliance.</textarea>
          <div class="sliders">
            <div class="slider-item"><label>Uptime SLA <span id="v_uptime">1.5x</span></label><input id="w_uptime" type="range" min="0.1" max="3" step="0.1" value="1.5" oninput="syncSliders()"></div>
            <div class="slider-item"><label>Recovery (RTO) <span id="v_rto">1.2x</span></label><input id="w_rto" type="range" min="0.1" max="3" step="0.1" value="1.2" oninput="syncSliders()"></div>
            <div class="slider-item"><label>Data Loss (RPO) <span id="v_rpo">1.0x</span></label><input id="w_rpo" type="range" min="0.1" max="3" step="0.1" value="1.0" oninput="syncSliders()"></div>
            <div class="slider-item"><label>Support Speed <span id="v_support">1.0x</span></label><input id="w_support" type="range" min="0.1" max="3" step="0.1" value="1.0" oninput="syncSliders()"></div>
            <div class="slider-item"><label>Penalty Credit <span id="v_penalty">1.0x</span></label><input id="w_penalty" type="range" min="0.1" max="3" step="0.1" value="1.0" oninput="syncSliders()"></div>
            <div class="slider-item"><label>Global Regions <span id="v_regions">1.0x</span></label><input id="w_regions" type="range" min="0.1" max="3" step="0.1" value="1.0" oninput="syncSliders()"></div>
          </div>
          <button onclick="runRecommend()" class="btn-primary">Analyze &amp; Rank Cloud Providers</button>
        </div>
        <div id="recOutput"></div>
      </div>

      <!-- TAB 2: COMPARE -->
      <div id="tab-cmp" class="tab-pane hidden">
        <div class="page-header">
          <h2>Normalized Multi-Cloud SLA Matrix</h2>
          <p>Live metrics dynamically updated from baseline SLAs and any documents uploaded from your laptop</p>
        </div>
        <div class="card">
          <div style="display:flex;justify-content:flex-end;margin-bottom:12px;">
            <span style="font-size:12px;color:#34d399;font-weight:600;">&#9733; Highlighted cells indicate category leader</span>
          </div>
          <table id="compareTable"></table>
        </div>
      </div>

      <!-- TAB 3: RAG CHAT -->
      <div id="tab-chat" class="tab-pane hidden">
        <div class="page-header">
          <h2>Grounded SLA Contract Q&amp;A (RAG)</h2>
          <p>Ask contractual questions backed by ChromaDB vector retrieval with exact document &amp; page citations</p>
        </div>
        <div class="card">
          <div class="presets">
            <span class="preset-label">Sample Queries:</span>
            <button class="preset-btn" onclick="askSample('What is Azure uptime SLA and penalty service credit?')">Azure Penalty Credits</button>
            <button class="preset-btn" onclick="askSample('Which provider offers dedicated Mumbai and Hyderabad regions in India?')">India Data Residency</button>
            <button class="preset-btn" onclick="askSample('Compare HIPAA and PCI-DSS compliance across AWS and GCP')">HIPAA &amp; PCI-DSS Clauses</button>
          </div>
          <div style="display:flex;gap:10px;margin-bottom:16px;">
            <select id="chatProvider" style="width:190px;">
              <option value="ALL">All Cloud Providers</option>
              <option value="AWS">AWS Only</option><option value="Azure">Azure Only</option>
              <option value="GCP">GCP Only</option><option value="Oracle">Oracle Only</option><option value="IBM">IBM Only</option>
            </select>
            <input type="text" id="chatInput" placeholder="Ask any contractual question about uptime, RTO, credits, or compliance..." onkeydown="if(event.key==='Enter') runChat()">
            <button onclick="runChat()" class="btn-primary" style="white-space:nowrap;">Query SLA KB</button>
          </div>
          <div id="chatOutput"></div>
        </div>
      </div>

      <!-- TAB 4: UPLOAD PDF/TXT -->
      <div id="tab-up" class="tab-pane hidden">
        <div class="page-header">
          <h2>Ingest Cloud Provider SLA Document</h2>
          <p>Upload an SLA PDF or TXT file from your laptop. PyMuPDF extracts clauses, indexes embeddings into ChromaDB, and updates provider SLA metrics live.</p>
        </div>
        <div class="card">
          <div style="display:flex;gap:12px;align-items:center;">
            <div style="width:230px;">
              <label style="font-size:12px;color:#94a3b8;display:block;margin-bottom:6px;font-weight:600;">Target Cloud Provider</label>
              <select id="upProvider">
                <option value="AWS">AWS (Amazon Web Services)</option>
                <option value="Azure">Microsoft Azure</option>
                <option value="GCP">Google Cloud (GCP)</option>
                <option value="Oracle">Oracle Cloud (OCI)</option>
                <option value="IBM">IBM Cloud</option>
              </select>
            </div>
            <div style="flex:1;">
              <label style="font-size:12px;color:#94a3b8;display:block;margin-bottom:6px;font-weight:600;">Select SLA File from Laptop (.pdf, .txt, .md)</label>
              <input type="file" id="pdfFile" accept=".pdf,.txt,.md" style="background:#060a14;padding:9px;border-radius:10px;border:1px solid rgba(148,163,184,0.2);width:100%;color:#cbd5e1;">
            </div>
            <div style="align-self:flex-end;">
              <button onclick="uploadPdf()" class="btn-green" style="white-space:nowrap;">Upload &amp; Embed</button>
            </div>
          </div>
          <p id="upStatus" style="color:#34d399;font-size:13px;font-weight:600;margin-top:12px;margin-bottom:0;"></p>
        </div>

        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">
            <h3 style="margin:0;font-size:15px;color:#f8fafc;">Active ChromaDB Knowledge Base Documents</h3>
            <button onclick="resetKB()" class="btn-danger">Clear Uploaded Files</button>
          </div>
          <table>
            <thead><tr><th>Document Name</th><th>Provider</th><th>Pages</th><th>Indexed Chunks</th><th>Source Type</th></tr></thead>
            <tbody id="fileRegistry"></tbody>
          </table>
        </div>
      </div>
    </main>
  </div>

<script>
function syncSliders() {
  ['uptime','rto','rpo','support','penalty','regions'].forEach(k => {
    document.getElementById('v_' + k).innerText = parseFloat(document.getElementById('w_' + k).value).toFixed(1) + 'x';
  });
}

function applyPreset(type) {
  const presets = {
    healthcare: { q: "Healthcare EHR workload requiring 99.99% uptime, RTO under 2 hours, HIPAA and GDPR compliance.", w: [2.2, 2.0, 1.8, 1.5, 1.0, 1.0] },
    fintech: { q: "Low-latency FinTech payment gateway requiring 99.995% availability, 1 hour RTO, 100% penalty credits, PCI-DSS and SOC2.", w: [2.8, 2.5, 2.2, 2.0, 2.2, 1.2] },
    global: { q: "Multi-region global SaaS platform needing maximum global regions, 99.99% uptime, and ISO27001 compliance.", w: [1.8, 1.2, 1.0, 1.0, 1.2, 2.8] }
  };
  const p = presets[type];
  document.getElementById('queryInput').value = p.q;
  ['uptime','rto','rpo','support','penalty','regions'].forEach((k, i) => document.getElementById('w_' + k).value = p.w[i]);
  syncSliders();
  runRecommend();
}

function showTab(id, title) {
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.add('hidden'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + id).classList.remove('hidden');
  document.getElementById('btn-' + id).classList.add('active');
  if (title) document.getElementById('breadcrumb').innerText = title;
  if (id === 'cmp') loadCompare();
  if (id === 'up') loadStats();
}

async function loadStats() {
  const res = await fetch('/api/stats');
  const s = await res.json();
  document.getElementById('chunkCount').innerText = s.chunks_indexed;
  document.getElementById('fileRegistry').innerHTML = s.files.length === 0 ? '<tr><td colspan="5" style="color:#64748b;text-align:center;">No custom SLA files uploaded yet. Upload a PDF above to index it.</td></tr>' : s.files.map(f =>
    `<tr><td>${f.filename}</td><td><strong>${f.provider}</strong></td><td>${f.pages}</td><td>${f.chunks} chunks</td><td><span class="chip">${f.type}</span></td></tr>`
  ).join('');
}

async function resetKB() {
  await fetch('/api/reset', {method:'POST'});
  document.getElementById('upStatus').innerText = 'Knowledge base Clear Uploaded Files.';
  loadStats();
  loadCompare();
  runRecommend();
}

async function runRecommend() {
  const query = document.getElementById('queryInput').value.trim() || "Enterprise cloud workload with 99.99% uptime and SOC2 compliance";
  const weights = {
    uptime: +document.getElementById('w_uptime').value, rto: +document.getElementById('w_rto').value,
    rpo: +document.getElementById('w_rpo').value, support: +document.getElementById('w_support').value,
    penalty: +document.getElementById('w_penalty').value, regions: +document.getElementById('w_regions').value
  };
  document.getElementById('recOutput').innerHTML = '<div class="card" style="color:#94a3b8;">Executing NLP constraint parser, ChromaDB semantic retrieval, and TOPSIS ideal-solution ranking...</div>';
  const res = await fetch('/api/query', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({query, weights})});
  const data = await res.json();

  let chipsHtml = '<div class="chips"><span style="font-size:12px;color:#94a3b8;">Extracted NLP Constraints:</span>';
  if (data.constraints.target_uptime) chipsHtml += `<span class="chip">Min Uptime: ${data.constraints.target_uptime}%</span>`;
  if (data.constraints.max_rto) chipsHtml += `<span class="chip">Max RTO: ${data.constraints.max_rto}h</span>`;
  data.constraints.required_compliance.forEach(t => chipsHtml += `<span class="chip">${t}</span>`);
  if (!data.constraints.target_uptime && !data.constraints.max_rto && data.constraints.required_compliance.length === 0) {
    chipsHtml += `<span class="chip">General Multi-Criteria Optimization</span>`;
  }
  chipsHtml += '</div>';

  let html = chipsHtml + `<div class="explain"><strong>Architectural Recommendation:</strong> ${data.explanation}</div>`;
  data.rankings.forEach((r, idx) => {
    const abbr = r.provider.slice(0, 3).toUpperCase();
    html += `<div class="rank-card ${idx===0 ? 'top-winner' : ''}">
      <div>
        <div class="prov-head">
          <span class="rank-badge">#${idx+1}</span>
          <span class="monogram">${abbr}</span>
          <strong style="font-size:17px;">${r.full_name}</strong>
          <span style="font-size:12px;color:#64748b;">(${r.provider})</span>
        </div>
        <div class="metric-strip">
          <span>Uptime: <strong>${r.metrics.uptime}%</strong></span>
          <span>RTO: <strong>${r.metrics.rto}h</strong></span>
          <span>RPO: <strong>${r.metrics.rpo}h</strong></span>
          <span>Support: <strong>${r.metrics.support}m</strong></span>
          <span>Credit: <strong>${r.metrics.penalty}%</strong></span>
          <span>Regions: <strong>${r.metrics.regions}</strong></span>
        </div>
        <div class="bars">
          <div class="bar-wrap">TOPSIS Criteria: ${r.topsis_score}%<div class="bar-bg"><div class="bar-fill" style="width:${r.topsis_score}%"></div></div></div>
          <div class="bar-wrap">RAG Semantic: ${r.semantic_score}%<div class="bar-bg"><div class="bar-fill" style="width:${r.semantic_score}%;background:#06b6d4;"></div></div></div>
          <div class="bar-wrap">Compliance Fit: ${r.compliance_score}%<div class="bar-bg"><div class="bar-fill" style="width:${r.compliance_score}%;background:#10b981;"></div></div></div>
        </div>
      </div>
      <div class="score-box">
        <div class="score">${r.final_score}<span style="font-size:13px;color:#64748b;">/100</span></div>
        ${r.meets_all ? '<span class="pass-tag">&#10003; Meets All Constraints</span>' : '<span class="warn-tag">&#9888; Partial SLA Gap</span>'}
      </div>
    </div>`;
  });
  document.getElementById('recOutput').innerHTML = html;
}

async function loadCompare() {
  const res = await fetch('/api/providers');
  const p = await res.json();
  const names = Object.keys(p);
  const rows = [
    ['Guaranteed Uptime (%)', 'uptime', '%', 'max'],
    ['Recovery Time Objective (RTO)', 'rto', ' hrs', 'min'],
    ['Recovery Point Objective (RPO)', 'rpo', ' hrs', 'min'],
    ['Enterprise Support Response', 'support', ' mins', 'min'],
    ['Max SLA Penalty Credit', 'penalty', '%', 'max'],
    ['Global Cloud Regions', 'regions', ' regions', 'max']
  ];
  let html = `<thead><tr><th>SLA Metric</th>${names.map(n=>`<th>${p[n].full_name}</th>`).join('')}</tr></thead><tbody>`;
  rows.forEach(([label, key, unit, mode]) => {
    const vals = names.map(n => p[n][key]);
    const best = mode === 'max' ? Math.max(...vals) : Math.min(...vals);
    html += `<tr><td><strong>${label}</strong></td>${names.map(n => {
      const isBest = p[n][key] === best;
      return `<td class="${isBest ? 'best-cell' : ''}">${p[n][key]}${unit} ${isBest ? '&#9733;' : ''}</td>`;
    }).join('')}</tr>`;
  });
  html += `<tr><td><strong>Compliance Certifications</strong></td>${names.map(n=>`<td style="font-size:12px;color:#cbd5e1;">${p[n].compliance.join(', ')}</td>`).join('')}</tr></tbody>`;
  document.getElementById('compareTable').innerHTML = html;
}

function askSample(q) {
  document.getElementById('chatInput').value = q;
  runChat();
}

async function runChat() {
  const question = document.getElementById('chatInput').value.trim();
  const provider = document.getElementById('chatProvider').value;
  if (!question) return;
  const res = await fetch('/api/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question, provider})});
  const data = await res.json();
  const srcHtml = data.sources.map(s => `<div class="src-box"><strong>${s.provider} &mdash; ${s.source} (Page ${s.page}):</strong> "${s.excerpt}"</div>`).join('');
  document.getElementById('chatOutput').innerHTML = `<div class="card" style="background:#070c18;"><div style="font-size:12.5px;color:#60a5fa;font-weight:600;margin-bottom:6px;">Q: ${question}</div><p style="margin-top:0;white-space:pre-line;line-height:1.6;">${data.answer}</p>${srcHtml}</div>` + document.getElementById('chatOutput').innerHTML;
  document.getElementById('chatInput').value = '';
}

async function uploadPdf() {
  const file = document.getElementById('pdfFile').files[0];
  if (!file) return alert('Please select a PDF or TXT file from your laptop first.');
  const fd = new FormData();
  fd.append('provider', document.getElementById('upProvider').value);
  fd.append('file', file);
  document.getElementById('upStatus').style.color = '#94a3b8';
  document.getElementById('upStatus').innerText = 'Extracting text, indexing vector chunks in ChromaDB, and parsing SLA metrics...';
  const res = await fetch('/api/upload', {method:'POST', body: fd});
  const data = await res.json();
  if (!res.ok) {
    document.getElementById('upStatus').style.color = '#f87171';
    document.getElementById('upStatus').innerText = 'Error: ' + (data.detail || 'Upload failed');
    return;
  }
  document.getElementById('upStatus').style.color = '#34d399';
  document.getElementById('upStatus').innerText = `Success: Ingested "${data.filename}" (${data.pages} pages, ${data.chunks_created} chunks) into ${data.provider} & updated live SLA metrics (Uptime: ${data.extracted_metrics.uptime}%, Credit: ${data.extracted_metrics.penalty}%)!`;
  loadStats();
  loadCompare();
  runRecommend();
}

loadStats(); loadCompare();
</script>
</body>
</html>"""





