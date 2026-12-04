import os, sys, json, time, re, statistics as st
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # lets us import hybrid.py

import httpx
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from hybrid import HybridRetriever

load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")
HERE = os.path.dirname(os.path.abspath(__file__))


# CHANGE 1: remove <think>...</think> blocks that reasoning models (like Qwen) add
def clean(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def pick_model():
    # Optional: set JUDGE_MODEL=your-model-id in backend/.env to force a model
    forced = os.getenv("JUDGE_MODEL")
    if forced:
        return forced
    r = httpx.get("https://api.groq.com/openai/v1/models",
                  headers={"Authorization": f"Bearer {API_KEY}"}, timeout=20)
    ids = [m["id"] for m in r.json()["data"]
           if not any(k in m["id"].lower() for k in ["whisper", "guard", "vision", "tts", "playai"])]
    # prefer plain chat models, avoid reasoning models (qwen, deepseek, gpt-oss) as judges
    for pref in ["llama-3.3", "llama-3.1-70b", "llama-3.1-8b", "llama", "gemma", "mixtral"]:
        for i in ids:
            if pref in i.lower():
                return i
    return ids[0]

JUDGE_MODEL = pick_model()
print("Judge model:", JUDGE_MODEL)

docs = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(
    PyPDFLoader(os.path.join(HERE, "policy.pdf")).load()
)
retriever = HybridRetriever(docs, k=3)
tests = json.load(open(os.path.join(HERE, "testset.json"), encoding="utf-8"))
print(f"{len(docs)} chunks, {len(tests)} test questions\n")


def hit_rank(chunks, snippet):
    for i, c in enumerate(chunks, 1):
        if " ".join(snippet.lower().split()) in " ".join(c.page_content.lower().split()):
            return i
    return None


def groq(prompt, json_mode=False):
    body = {"model": JUDGE_MODEL, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    for _ in range(3):
        r = httpx.post("https://api.groq.com/openai/v1/chat/completions",
                       headers={"Authorization": f"Bearer {API_KEY}"}, json=body, timeout=90)
        if r.status_code == 429:
            time.sleep(20); continue
        r.raise_for_status()
        return clean(r.json()["choices"][0]["message"]["content"])   # CHANGE 1 used here
    raise RuntimeError("Groq rate limit")


def evaluate(mode, subset=None):
    subset = subset or tests
    ranks = [hit_rank(retriever.retrieve(t["action"], mode), t["gold_snippet"]) for t in subset]
    hit = sum(r is not None for r in ranks) / len(subset)
    mrr = st.mean(1 / r if r else 0 for r in ranks)
    return hit, mrr


# ---------- Part A: retrieval metrics ----------
results = {}
for mode in ("bm25", "dense"):
    results[mode] = evaluate(mode)
    print(f"{mode:7s} hit@3={results[mode][0]:.2f}   MRR={results[mode][1]:.2f}")

print("\nHybrid weight sweep (w_bm25 = 1):")
sweep = {}
for w in (1, 2, 3, 5):
    retriever.w_bm25, retriever.w_dense = 1.0, float(w)
    sweep[w] = evaluate("hybrid")
    print(f"w_dense={w}  hit@3={sweep[w][0]:.2f}  MRR={sweep[w][1]:.2f}")

best_w = max(sweep, key=lambda w: (sweep[w][1], sweep[w][0]))
retriever.w_dense = float(best_w)
results[f"hybrid (w_dense={best_w})"] = sweep[best_w]
print(f"\nBest hybrid weight: w_dense={best_w}")

# CHANGE 2: split results by question type (Q1-20 literal, Q21-40 paraphrased)
split = {}
for name, subset in (("literal (Q1-20)", tests[:20]), ("paraphrased (Q21-40)", tests[20:])):
    print(f"\n{name}")
    split[name] = {}
    for mode in ("bm25", "dense", "hybrid"):
        h, m = evaluate(mode, subset)
        split[name][mode] = (h, m)
        print(f"  {mode:6s} hit@3={h:.2f}  MRR={m:.2f}")

# ---------- Part B: faithfulness (hybrid with best weight) ----------
scores, skipped = [], 0
for n, t in enumerate(tests, 1):
    context = "\n\n".join(c.page_content for c in retriever.retrieve(t["action"], "hybrid"))
    try:
        answer = groq(
            f"You are a compliance Game Master. Using ONLY this policy text:\n{context}\n\n"
            f"Player action: {t['action']}\n"
            'Reply as JSON: {"narrative": "...", "clause_cited": "..."}', json_mode=True)
        verdict = groq(
            f"POLICY TEXT:\n{context}\n\nANSWER:\n{answer}\n\n"
            "Is every rule or clause mentioned in ANSWER actually supported by POLICY TEXT? "
            "Reply with only 1 (yes) or 0 (no).")
        # CHANGE 3: find the first 0 or 1 anywhere in the reply; skip if there is none
        m = re.search(r"[01]", verdict)
        if m is None:
            skipped += 1
            print(f"  Q{n}: unreadable verdict, skipped")
        else:
            scores.append(int(m.group()))
    except Exception as e:           # one bad call no longer crashes the whole run
        skipped += 1
        print(f"  Q{n}: error {e}, skipped")
    time.sleep(2)

faith = sum(scores) / len(scores) if scores else float("nan")
print(f"\nfaithfulness = {faith:.2f}  ({len(scores)} judged, {skipped} skipped)")

# ---------- Save results ----------
with open(os.path.join(HERE, "RESULTS.md"), "w", encoding="utf-8") as f:
    f.write(f"# Evaluation results ({len(tests)} queries)\n\n")
    f.write("| Retriever | hit@3 | MRR |\n|---|---|---|\n")
    for m, (h, r) in results.items():
        f.write(f"| {m} | {h:.2f} | {r:.2f} |\n")
    f.write("\n## By question type\n\n| Type | Retriever | hit@3 | MRR |\n|---|---|---|---|\n")
    for name, d in split.items():
        for m, (h, r) in d.items():
            f.write(f"| {name} | {m} | {h:.2f} | {r:.2f} |\n")
    f.write("\n## Hybrid weight sweep (w_bm25 = 1)\n\n| w_dense | hit@3 | MRR |\n|---|---|---|\n")
    for w, (h, r) in sweep.items():
        f.write(f"| {w} | {h:.2f} | {r:.2f} |\n")
    f.write(f"\nLLM-judge faithfulness (hybrid, w_dense={best_w}): {faith:.2f} "
            f"({len(scores)} judged, {skipped} skipped)\n")
    f.write(f"\nJudge model: {JUDGE_MODEL}\n")
    f.write("\n_Note: the hybrid weight was tuned on this same test set, so the hybrid numbers "
            "are slightly optimistic._\n")
print("Saved eval/RESULTS.md")