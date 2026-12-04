# ⚖️ Bureaucracy Survival RPG

> A turn-based RPG where your survival depends on how well you follow the rules — sourced directly from your own policy documents.

**Live Demo:** [bureaucracy-rpg-rag.vercel.app](https://bureaucracy-rpg-rag.vercel.app)  |  **Backend API:** [bureaucracy-rpg-rag.onrender.com](https://bureaucracy-rpg-rag.onrender.com)

---

## 🎮 What Is This?

**Bureaucracy Survival RPG** is a web game powered by **Retrieval-Augmented Generation (RAG)**. You upload any company policy PDF (HR handbook, expense policy, compliance guide, etc.), and the game's AI Game Master reads it in real-time to judge your in-game actions against the actual rules inside that document.

Every decision you make — expensing a client dinner, requesting equipment, skipping a form — is evaluated for **compliance**, **budget impact**, and **sanity cost** based on the document *you* provided.

---

## ✨ Features

- 📄 **Upload any policy PDF** — the game adapts to *your* rules
- 🤖 **AI-powered Game Master** — uses Groq (Llama) to narrate consequences and cite exact document clauses
- 🧠 **Dynamic Conversation History** — the Game Master remembers your previous moves, escalating consequences for repeat violations or praising compliance streaks
- 🔍 **Switchable retrieval** — BM25 keyword search, dense vector search (BGE embeddings + FAISS), or **weighted hybrid search** that fuses both with Reciprocal Rank Fusion
- 📏 **Built-in evaluation harness** — measures hit@3, MRR and LLM-as-judge faithfulness, with the results committed to the repo (see [Evaluation](#-evaluation))
- 📊 **Live Player HUD** — tracks Compliance %, Budget ($), and Sanity % in real-time
- ⚡ **Quick Action Presets** — one-click scenarios to jump straight into gameplay
- 🛡️ **Rate Limiting** — 20 evaluations per user per hour to protect API quota
- 🔁 **Auto Model Detection** — automatically fetches available Groq models at runtime; never breaks on model deprecations
- 💀 **Game Over States** — compliance or sanity hitting 0 ends the run

---

## 🛠️ Tech Stack

| Layer               | Technology                                                        |
| ------------------- | ----------------------------------------------------------------- |
| **Frontend**        | React 19, Vite, Tailwind CSS v4, Lucide Icons                     |
| **Backend**         | FastAPI, Python 3.11                                              |
| **RAG / Retrieval** | LangChain `BM25Retriever` (`rank_bm25`) + FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX) + FAISS, fused with weighted Reciprocal Rank Fusion |
| **PDF Parsing**     | PyPDFLoader (`pypdf`)                                             |
| **LLM**             | Groq API — Llama 3.x (auto-detected, free tier)                   |
| **HTTP Client**     | `httpx` — direct REST calls, no SDK needed                        |
| **Evaluation**      | Custom harness: hit@3, MRR, LLM-as-judge faithfulness             |
| **Frontend Deploy** | Vercel                                                            |
| **Backend Deploy**  | Render                                                            |

---

## 🏗️ Project Structure

```
bureaucracy-rpg-rag/
├── backend/
│   ├── main.py            # FastAPI app — /upload, /evaluate, /models endpoints
│   ├── hybrid.py          # BM25 + dense (FAISS) + weighted RRF hybrid retriever
│   ├── eval/
│   │   ├── run_eval.py    # Evaluation harness (retrieval metrics + faithfulness)
│   │   ├── testset.json   # 40 labelled policy queries
│   │   ├── policy.pdf     # Sample policy used for evaluation
│   │   └── RESULTS.md     # Latest results written by run_eval.py
│   ├── requirements.txt   # Python dependencies
│   └── .python-version    # Python 3.11
├── frontend/
│   ├── src/
│   │   ├── App.jsx        # Main game UI (upload, HUD, chat terminal)
│   │   ├── App.css        # Neobrutalist styling
│   │   └── main.jsx       # React entry point
│   ├── package.json
│   └── vite.config.js
├── render.yaml            # Render deployment config
└── .gitignore
```

---

## 🚀 Running Locally

### Prerequisites

- Python 3.11+
- Node.js 18+
- A [Groq](https://console.groq.com) API key (free, no credit card needed)

### 1. Clone the repo

```bash
git clone https://github.com/Sakshisen12/bureaucracy-rpg-rag.git
cd bureaucracy-rpg-rag
```

### 2. Set up the backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

Create a `.env` file in the `backend/` folder:

```
GROQ_API_KEY=your_groq_api_key_here
```

> Get your free API key at [console.groq.com](https://console.groq.com) → API Keys → Create key (starts with `gsk_...`)

Start the backend:

```bash
uvicorn main:app --reload --port 8000
```

The API will be live at `http://localhost:8000`.

> **Note:** Locally the retriever defaults to **dense** mode. The first PDF upload downloads the embedding model (~130 MB) and is slower; after that it is cached.

### 3. Set up the frontend

```bash
cd ../frontend
npm install
```

In `frontend/src/App.jsx`, update the API base URL for local development:

```js
const API_BASE_URL = 'http://localhost:8000';
```

Start the frontend:

```bash
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## 🔀 Retrieval Modes

The retriever is selected with the `RETRIEVAL_MODE` environment variable.

| Value    | Behaviour                                                                 | Memory   |
| -------- | ------------------------------------------------------------------------- | -------- |
| `dense`  | Vector search only (BGE embeddings + FAISS). **Best accuracy in evaluation.** (default locally) | High     |
| `hybrid` | BM25 + dense, fused with weighted Reciprocal Rank Fusion (`w_dense=2`)    | High     |
| `bm25`   | Keyword search only. No embedding model is loaded.                        | Low      |

The **deployed demo runs `RETRIEVAL_MODE=bm25`**, because Render's free tier has a 512 MB memory limit and the embedding model plus FAISS exceed it. To use dense or hybrid search, run locally or deploy to an instance with 1 GB+ of RAM and remove the variable (or set it to `dense` / `hybrid`).

---

## 📏 Evaluation

The repo includes a reproducible harness that compares the three retrievers and checks answer faithfulness.

**Setup:** the [Sightsavers UK Expenses Policy (2017)]([https://www.sightsavers.org/](https://www.sightsavers.org/wp-content/uploads/2017/08/Sightsavers-UK-expense-policy-2017.pdf)) — 26 pages, split into 123 chunks of ~500 characters — and **40 hand-written queries**. Each query has a `gold_snippet`, a short passage that the correct clause must contain. 20 queries use the policy's own wording (literal) and 20 use everyday wording (paraphrased), e.g. *"Can I expense my coffee and snacks on the train to London?"*

**Metrics**
- **hit@3** — fraction of queries where the correct clause appears in the top 3 retrieved chunks
- **MRR** — mean reciprocal rank of the correct clause (higher means it ranks nearer the top)
- **Faithfulness** — an LLM judge checks whether the Game Master's answer is supported by the retrieved text (1 = supported, 0 = not)

### Retrieval results (40 queries)

| Retriever                   | hit@3    | MRR      |
| --------------------------- | -------- | -------- |
| BM25 (original)             | 0.53     | 0.41     |
| Hybrid (BM25 + dense, w_dense=2) | 0.72 | 0.63     |
| **Dense (BGE + FAISS)**     | **0.82** | **0.69** |

### By question type

| Question type        | Retriever | hit@3 | MRR  |
| -------------------- | --------- | ----- | ---- |
| Literal (Q1–20)      | BM25      | 0.65  | 0.56 |
|                      | Dense     | 0.90  | 0.76 |
|                      | Hybrid    | 0.80  | 0.72 |
| Paraphrased (Q21–40) | BM25      | 0.40  | 0.26 |
|                      | Dense     | 0.75  | 0.62 |
|                      | Hybrid    | 0.65  | 0.54 |

### Hybrid weight sweep (BM25 weight = 1)

| w_dense | hit@3 | MRR  |
| ------- | ----- | ---- |
| 1       | 0.70  | 0.59 |
| 2       | 0.72  | 0.63 |
| 3       | 0.72  | 0.63 |
| 5       | 0.72  | 0.62 |

### Answer faithfulness

**0.85** — 34 of 40 generated answers were judged fully supported by the retrieved policy text (0 skipped; judge model: `openai/gpt-oss-120b`).

### Takeaways

- Both embedding-based methods clearly beat BM25. Dense retrieval raised hit@3 from **53% to 82%**.
- BM25 struggles most on paraphrased questions (hit@3 0.40), where the user's words differ from the policy's wording.
- On this test set, weighted hybrid fusion (0.72) landed between BM25 and dense rather than beating dense, because the weaker BM25 ranking dilutes the fused result.

### Limitations

- Small test set: 40 queries on **one** policy document, so a single query moves a score by 2.5 points (5 points within each 20-query half). Treat the gaps as clear, not precise.
- The hybrid weight was tuned on the same queries it is reported on, so the hybrid numbers are slightly optimistic.
- The same LLM family generates and judges the answers, which can inflate faithfulness. Faithfulness measures support by the retrieved text, not whether the answer is correct.

### Reproduce

```bash
cd backend
python eval/run_eval.py
```

The script prints all tables and writes them to `backend/eval/RESULTS.md`. It uses `GROQ_API_KEY` from `backend/.env` and picks an available Groq model automatically; set `JUDGE_MODEL=<model-id>` in `.env` to force one. The faithfulness step makes ~80 API calls and takes a few minutes.

---

## 🌐 Deployment

### Backend → Render

The `render.yaml` at the root handles backend deployment automatically.

1. Push this repo to GitHub
2. Go to [Render](https://render.com) → **New Web Service** → connect your repo
3. Render will auto-detect `render.yaml` and configure the service
4. Add these environment variables in the Render dashboard under **Environment**:
   - `GROQ_API_KEY` — your Groq key
   - `RETRIEVAL_MODE=bm25` — required on the 512 MB free tier (see [Retrieval Modes](#-retrieval-modes))

### Frontend → Vercel

1. Go to [Vercel](https://vercel.com) → **New Project** → import your repo
2. Set **Root Directory** to `frontend`
3. Vercel will auto-detect Vite and deploy
4. Make sure `API_BASE_URL` in `App.jsx` points to your Render backend URL

---

## 📡 API Reference

### `GET /`

Health check.

**Response:**

```json
{
  "status": "online",
  "message": "Bureaucracy RPG API is running!",
  "rate_limit": "20 evaluations/hour per user",
  "active_model": "llama-3.1-8b-instant"
}
```

### `GET /models`

Lists all available Groq text-chat models for the configured API key. Useful for debugging.

**Response:**

```json
{
  "available_text_models": ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
  "active_model": "llama-3.1-8b-instant"
}
```

### `POST /upload`

Upload and index a PDF policy document.

- **Body:** `multipart/form-data` with field `file` (PDF)
- **Response:** `{ "status": "success", "message": "Processed N chunks from M pages" }`

### `POST /evaluate`

Evaluate a player action against the loaded document.

**Request body:**

```json
{
  "action": "Expense a $400 client dinner",
  "game_state": {
    "compliance": 85,
    "budget": 420,
    "sanity": 70
  },
  "conversation_history": [
    { "role": "user", "content": "Requested ergonomic chair without approval" },
    { "role": "assistant", "content": "HR denied your chair request citing Form 22-A." }
  ]
}
```

**Response:**

```json
{
  "narrative": "Your dinner receipt triggers Section 4.2...",
  "clause_cited": "Section 4.2 — Entertainment Expense Limit",
  "compliance_change": -15,
  "budget_change": -400,
  "sanity_change": -5
}
```

---

## ⚙️ How It Works

```
User uploads PDF
      ↓
PyPDFLoader parses the document
      ↓
RecursiveCharacterTextSplitter splits into ~500-character chunks
      ↓
Chunks are indexed twice:
   • BM25 (keyword index)
   • BGE embeddings → FAISS (vector index)      [skipped when RETRIEVAL_MODE=bm25]
      ↓
User submits an action
      ↓
Retrieval (per RETRIEVAL_MODE):
   • bm25   → top 3 keyword matches
   • dense  → top 3 nearest vectors
   • hybrid → both rankings merged with weighted Reciprocal Rank Fusion
      ↓
Chunks + action + game state → Groq (Llama) prompt
      ↓
Groq returns structured JSON (narrative, clause, stat changes)
      ↓
Frontend updates HUD and renders the response in the terminal
```

**Reciprocal Rank Fusion:** each chunk earns `weight / (60 + rank)` from every ranking it appears in; the chunks with the highest total score are returned.

---

## 🔒 Rate Limiting

The `/evaluate` endpoint is rate-limited to **20 requests per IP per hour** to protect the Groq API key quota. Exceeding the limit returns HTTP `429`. The limit resets every hour (stored in-memory; resets on redeploy).

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

MIT — feel free to use this for your own projects, hackathons, or compliance training (we're not responsible for any actual HR violations 😄).

---

*Built with ☕ and an unhealthy respect for bureaucracy.*
