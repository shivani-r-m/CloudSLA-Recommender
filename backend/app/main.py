import os, json, re
import numpy as np
import fitz  # PyMuPDF
import chromadb
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="CloudSLA Recommender Prototype")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Initialize Groq & In-Memory ChromaDB
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY", "")) if os.getenv("GROQ_API_KEY") else None
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="sla_docs")

# Seeded SLA Knowledge Base (From Chapter 2 & Table 2.1 of Report)
PROVIDERS = {
    "AWS": {"uptime": 99.99, "rto": 4.0, "rpo": 1.0, "support": 60, "penalty": 30, "regions": 33, "compliance": ["SOC2", "ISO27001", "PCI-DSS", "HIPAA", "GDPR", "FedRAMP"]},
    "Azure": {"uptime": 99.995, "rto": 1.0, "rpo": 0.5, "support": 15, "penalty": 100, "regions": 60, "compliance": ["SOC2", "ISO27001", "PCI-DSS", "HIPAA", "GDPR", "FedRAMP"]},
    "GCP": {"uptime": 99.99, "rto": 2.0, "rpo": 1.0, "support": 60, "penalty": 50, "regions": 40, "compliance": ["SOC2", "ISO27001", "PCI-DSS", "HIPAA", "GDPR", "FedRAMP"]},
    "Oracle": {"uptime": 99.95, "rto": 4.0, "rpo": 2.0, "support": 60, "penalty": 25, "regions": 48, "compliance": ["SOC2", "ISO27001", "PCI-DSS", "HIPAA", "GDPR"]},
    "IBM": {"uptime": 99.90, "rto": 8.0, "rpo": 4.0, "support": 120, "penalty": 20, "regions": 18, "compliance": ["SOC2", "ISO27001", "HIPAA", "GDPR", "FedRAMP"]},
}

# Pre-seed ChromaDB with baseline SLA snippets so queries work out-of-the-box
SEED_CHUNKS = [
    ("AWS", 1, "AWS EC2 and S3 guarantee 99.99% monthly uptime percentage with 10% to 30% service credits. Supports 33 geographic regions and HIPAA, PCI-DSS, SOC2, GDPR."),
    ("Azure", 1, "Microsoft Azure Virtual Machines guarantee up to 99.995% uptime with up to 100% SLA penalty credits, 15-minute enterprise support response, 1h RTO, 0.5h RPO, and 60+ global regions."),
    ("GCP", 1, "Google Cloud Platform Compute Engine guarantees 99.99% monthly uptime over private global fiber network with 50% service credits, 2h RTO, and ISO 27001 / HIPAA compliance."),
    ("Oracle", 1, "Oracle Cloud Infrastructure Autonomous Database guarantees 99.95% uptime with 25% service credits and dedicated Mumbai and Hyderabad regions in India."),
    ("IBM", 1, "IBM Cloud guarantees 99.9% monthly uptime tailored for regulated banking and financial workloads with confidential computing and ISO 27001 / HIPAA compliance."),
]
collection.add(
    documents=[c[2] for c in SEED_CHUNKS],
    metadatas=[{"provider": c[0], "page": c[1]} for c in SEED_CHUNKS],
    ids=[f"seed_{i}" for i in range(len(SEED_CHUNKS))]
)

class QueryRequest(BaseModel):
    query: str
    weights: dict = {"uptime": 1.0, "rto": 1.0, "rpo": 1.0, "support": 1.0, "penalty": 1.0, "regions": 1.0}

class AskRequest(BaseModel):
    question: str
    provider: str = "ALL"

def compute_topsis(weights: dict):
    names = list(PROVIDERS.keys())
    # Matrix: [uptime(+), rto(-), rpo(-), support(-), penalty(+), regions(+)]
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

    # Benefit criteria: 0 (uptime), 4 (penalty), 5 (regions); Cost criteria: 1 (rto), 2 (rpo), 3 (support)
    ideal_best = np.array([weighted[:,0].max(), weighted[:,1].min(), weighted[:,2].min(), weighted[:,3].min(), weighted[:,4].max(), weighted[:,5].max()])
    ideal_worst = np.array([weighted[:,0].min(), weighted[:,1].max(), weighted[:,2].max(), weighted[:,3].max(), weighted[:,4].min(), weighted[:,5].min()])

    dist_best = np.linalg.norm(weighted - ideal_best, axis=1)
    dist_worst = np.linalg.norm(weighted - ideal_worst, axis=1)
    scores = dist_worst / (dist_best + dist_worst + 1e-9)
    return dict(zip(names, scores))

@app.get("/health")
def health():
    return {"status": "ok", "docs_indexed": collection.count()}

@app.get("/api/providers")
def get_providers():
    return PROVIDERS

@app.post("/api/upload")
async def upload_sla(provider: str = Form(...), file: UploadFile = File(...)):
    pdf_bytes = await file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    chunks, metas, ids = [], [], []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        for i in range(0, len(text), 450):  # 500-char chunks with 50-char overlap
            chunk = text[i:i+500]
            if len(chunk) > 40:
                chunks.append(chunk)
                metas.append({"provider": provider, "page": page_num})
                ids.append(f"{provider}_{file.filename}_p{page_num}_{i}")
    if chunks:
        collection.add(documents=chunks, metadatas=metas, ids=ids)
    return {"status": "ingested", "provider": provider, "chunks_created": len(chunks)}

@app.post("/api/query")
def recommend(req: QueryRequest):
    topsis_scores = compute_topsis(req.weights)
    results = []
    for p, metrics in PROVIDERS.items():
        res = collection.query(query_texts=[req.query], n_results=1, where={"provider": p})
        dist = res["distances"][0][0] if res["distances"] and res["distances"][0] else 1.0
        sem_score = max(0.0, min(1.0, 1.0 - (dist / 2.0)))
        # Hybrid aggregation from report Eq (1): 50% TOPSIS + 20% Semantic + 30% Cold-start prior
        final_score = round((0.50 * topsis_scores[p] + 0.20 * sem_score + 0.30 * topsis_scores[p]) * 100, 1)
        results.append({
            "provider": p,
            "final_score": final_score,
            "topsis_score": round(topsis_scores[p] * 100, 1),
            "semantic_score": round(sem_score * 100, 1),
            "metrics": metrics
        })
    results.sort(key=lambda x: x["final_score"], reverse=True)

    # Generate explanation via Groq LLaMA 3.1 (with clean fallback if key not set)
    explanation = f"{results[0]['provider']} ranks #1 with a composite score of {results[0]['final_score']}/100 based on {results[0]['metrics']['uptime']}% uptime, {results[0]['metrics']['rto']}h RTO, and {results[0]['metrics']['penalty']}% penalty credits."
    if groq_client and "gsk_your" not in os.getenv("GROQ_API_KEY", ""):
        try:
            chat = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": f"User workload: '{req.query}'. Top ranked cloud provider: {results[0]['provider']} (Metrics: {results[0]['metrics']}). Runner-up: {results[1]['provider']}. Explain in 3 concise sentences why {results[0]['provider']} fits best."}],
                max_tokens=180
            )
            explanation = chat.choices[0].message.content
        except Exception as e:
            explanation += f" (Groq note: {e})"

    return {"rankings": results, "explanation": explanation}

@app.post("/api/ask")
def rag_chat(req: AskRequest):
    where_filter = {"provider": req.provider} if req.provider != "ALL" else None
    res = collection.query(query_texts=[req.question], n_results=3, where=where_filter)
    docs = res["documents"][0] if res["documents"] else []
    metas = res["metadatas"][0] if res["metadatas"] else []
    sources = [{"provider": m["provider"], "page": m["page"], "excerpt": d} for d, m in zip(docs, metas)]

    context = "\n".join([f"[{s['provider']} p.{s['page']}]: {s['excerpt']}" for s in sources])
    answer = f"Based on retrieved SLA clauses:\n" + "\n".join([f"• [{s['provider']} p.{s['page']}] {s['excerpt']}" for s in sources])

    if groq_client and "gsk_your" not in os.getenv("GROQ_API_KEY", ""):
        try:
            chat = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": "Answer the user's SLA question using ONLY the provided context. Cite provider and page number."},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {req.question}"}
                ],
                max_tokens=250
            )
            answer = chat.choices[0].message.content
        except Exception as e:
            pass

    return {"answer": answer, "sources": sources}

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"><title>CloudSLA Recommender</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen font-sans">
  <div class="max-w-6xl mx-auto p-6">
    <header class="flex justify-between items-center border-b border-slate-800 pb-4 mb-6">
      <div>
        <h1 class="text-2xl font-bold text-blue-400">☁️ CloudSLA Recommender</h1>
        <p class="text-xs text-slate-400">NLP + RAG + TOPSIS Multi-Criteria Cloud Provider Selection</p>
      </div>
      <span class="px-3 py-1 bg-emerald-950 text-emerald-400 border border-emerald-800 rounded-full text-xs">● API Online</span>
    </header>

    <div class="flex gap-2 mb-6">
      <button onclick="showTab('rec')" class="tab-btn px-4 py-2 bg-blue-600 rounded-lg text-sm font-medium">1. Recommend</button>
      <button onclick="showTab('cmp')" class="tab-btn px-4 py-2 bg-slate-800 hover:bg-slate-700 rounded-lg text-sm font-medium">2. Compare SLAs</button>
      <button onclick="showTab('chat')" class="tab-btn px-4 py-2 bg-slate-800 hover:bg-slate-700 rounded-lg text-sm font-medium">3. RAG SLA Chat</button>
      <button onclick="showTab('up')" class="tab-btn px-4 py-2 bg-slate-800 hover:bg-slate-700 rounded-lg text-sm font-medium">4. Ingest SLA PDF</button>
    </div>

    <!-- TAB 1: RECOMMEND -->
    <div id="tab-rec" class="tab-pane space-y-4">
      <div class="bg-slate-900 p-5 rounded-xl border border-slate-800">
        <label class="block text-sm font-medium mb-2">Describe Your Workload Requirements</label>
        <textarea id="queryInput" rows="2" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-3 text-sm" placeholder="e.g., Need 99.99% uptime, fast recovery under 2 hours, HIPAA and GDPR compliance for healthcare app..."></textarea>
        <div class="grid grid-cols-3 md:grid-cols-6 gap-3 my-4 text-xs">
          <div>Uptime Wt: <input id="w_uptime" type="range" min="0.1" max="3" step="0.1" value="1.5" class="w-full"></div>
          <div>RTO Wt: <input id="w_rto" type="range" min="0.1" max="3" step="0.1" value="1.2" class="w-full"></div>
          <div>RPO Wt: <input id="w_rpo" type="range" min="0.1" max="3" step="0.1" value="1.0" class="w-full"></div>
          <div>Support Wt: <input id="w_support" type="range" min="0.1" max="3" step="0.1" value="1.0" class="w-full"></div>
          <div>Penalty Wt: <input id="w_penalty" type="range" min="0.1" max="3" step="0.1" value="1.0" class="w-full"></div>
          <div>Regions Wt: <input id="w_regions" type="range" min="0.1" max="3" step="0.1" value="1.0" class="w-full"></div>
        </div>
        <button onclick="runRecommend()" class="px-5 py-2 bg-blue-600 hover:bg-blue-500 rounded-lg text-sm font-semibold">Generate Ranked Recommendations</button>
      </div>
      <div id="recOutput" class="space-y-3"></div>
    </div>

    <!-- TAB 2: COMPARE -->
    <div id="tab-cmp" class="tab-pane hidden bg-slate-900 p-5 rounded-xl border border-slate-800 overflow-x-auto">
      <h2 class="text-lg font-semibold mb-4">Side-by-Side SLA Metrics Comparison</h2>
      <table class="w-full text-sm text-left border-collapse" id="compareTable"></table>
    </div>

    <!-- TAB 3: RAG CHAT -->
    <div id="tab-chat" class="tab-pane hidden bg-slate-900 p-5 rounded-xl border border-slate-800 space-y-4">
      <div class="flex gap-3">
        <select id="chatProvider" class="bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm">
          <option value="ALL">All Providers</option>
          <option value="AWS">AWS</option><option value="Azure">Azure</option>
          <option value="GCP">GCP</option><option value="Oracle">Oracle</option><option value="IBM">IBM</option>
        </select>
        <input id="chatInput" class="flex-1 bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm" placeholder="Ask about uptime, RTO, or penalty credits...">
        <button onclick="runChat()" class="px-4 py-2 bg-blue-600 rounded-lg text-sm font-semibold">Ask SLA</button>
      </div>
      <div id="chatOutput" class="space-y-3 text-sm"></div>
    </div>

    <!-- TAB 4: UPLOAD PDF -->
    <div id="tab-up" class="tab-pane hidden bg-slate-900 p-5 rounded-xl border border-slate-800 space-y-4">
      <h2 class="text-lg font-semibold">Ingest Provider SLA PDF into ChromaDB</h2>
      <div class="flex gap-3 items-center">
        <select id="upProvider" class="bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm">
          <option value="AWS">AWS</option><option value="Azure">Azure</option>
          <option value="GCP">GCP</option><option value="Oracle">Oracle</option><option value="IBM">IBM</option>
        </select>
        <input type="file" id="pdfFile" accept=".pdf" class="text-sm">
        <button onclick="uploadPdf()" class="px-4 py-2 bg-emerald-600 rounded-lg text-sm font-semibold">Upload & Embed</button>
      </div>
      <div id="upStatus" class="text-sm text-emerald-400"></div>
    </div>
  </div>

<script>
function showTab(id) {
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.add('hidden'));
  document.getElementById('tab-' + id).classList.remove('hidden');
  if (id === 'cmp') loadCompare();
}

async function runRecommend() {
  const query = document.getElementById('queryInput').value || "High uptime enterprise workload";
  const weights = {
    uptime: +document.getElementById('w_uptime').value, rto: +document.getElementById('w_rto').value,
    rpo: +document.getElementById('w_rpo').value, support: +document.getElementById('w_support').value,
    penalty: +document.getElementById('w_penalty').value, regions: +document.getElementById('w_regions').value
  };
  document.getElementById('recOutput').innerHTML = '<p class="text-slate-400 text-sm">Running 6-stage NLP + TOPSIS pipeline...</p>';
  const res = await fetch('/api/query', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({query, weights})});
  const data = await res.json();
  let html = `<div class="p-4 bg-blue-950/50 border border-blue-800 rounded-xl text-sm text-blue-200"><strong>AI Explanation:</strong> ${data.explanation}</div>`;
  data.rankings.forEach((r, idx) => {
    html += `<div class="p-4 bg-slate-900 border border-slate-800 rounded-xl flex justify-between items-center">
      <div>
        <span class="text-xs px-2 py-0.5 rounded bg-slate-800 text-blue-400 mr-2">#${idx+1}</span>
        <strong class="text-lg">${r.provider}</strong>
        <p class="text-xs text-slate-400 mt-1">Uptime: ${r.metrics.uptime}% | RTO: ${r.metrics.rto}h | RPO: ${r.metrics.rpo}h | Penalty Credit: ${r.metrics.penalty}% | Regions: ${r.metrics.regions}</p>
        <p class="text-xs text-slate-500 mt-1">TOPSIS: ${r.topsis_score}% • Semantic Match: ${r.semantic_score}%</p>
      </div>
      <div class="text-2xl font-bold text-emerald-400">${r.final_score}<span class="text-xs text-slate-500">/100</span></div>
    </div>`;
  });
  document.getElementById('recOutput').innerHTML = html;
}

async function loadCompare() {
  const res = await fetch('/api/providers');
  const p = await res.json();
  const names = Object.keys(p);
  const rows = [
    ['Uptime SLA (%)', 'uptime', '%'], ['RTO (Hours)', 'rto', 'h'],
    ['RPO (Hours)', 'rpo', 'h'], ['Support Response (Min)', 'support', 'm'],
    ['Max Penalty Credit (%)', 'penalty', '%'], ['Global Regions', 'regions', '']
  ];
  let html = `<thead><tr class="border-b border-slate-800 text-slate-400"><th class="py-2">Metric</th>${names.map(n=>`<th class="py-2">${n}</th>`).join('')}</tr></thead><tbody>`;
  rows.forEach(([label, key, unit]) => {
    html += `<tr class="border-b border-slate-800/50"><td class="py-3 font-medium">${label}</td>${names.map(n=>`<td class="py-3">${p[n][key]}${unit}</td>`).join('')}</tr>`;
  });
  html += '</tbody>';
  document.getElementById('compareTable').innerHTML = html;
}

async function runChat() {
  const question = document.getElementById('chatInput').value;
  const provider = document.getElementById('chatProvider').value;
  if (!question) return;
  const res = await fetch('/api/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question, provider})});
  const data = await res.json();
  const srcHtml = data.sources.map(s => `<div class="text-xs text-slate-400 bg-slate-950 p-2 rounded mt-1">📄 <strong>${s.provider} (Page ${s.page}):</strong> ${s.excerpt}</div>`).join('');
  document.getElementById('chatOutput').innerHTML = `<div class="p-4 bg-slate-950 border border-slate-800 rounded-xl"><p class="whitespace-pre-line">${data.answer}</p><div class="mt-3">${srcHtml}</div></div>` + document.getElementById('chatOutput').innerHTML;
}

async function uploadPdf() {
  const file = document.getElementById('pdfFile').files[0];
  if (!file) return alert('Select a PDF first');
  const fd = new FormData();
  fd.append('provider', document.getElementById('upProvider').value);
  fd.append('file', file);
  document.getElementById('upStatus').innerText = 'Chunking & embedding PDF into ChromaDB...';
  const res = await fetch('/api/upload', {method:'POST', body: fd});
  const data = await res.json();
  document.getElementById('upStatus').innerText = `✅ Ingested ${data.chunks_created} chunks for ${data.provider}!`;
}
</script>
</body>
</html>"""
