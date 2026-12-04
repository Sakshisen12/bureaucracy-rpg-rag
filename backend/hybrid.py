import os
from langchain_community.retrievers import BM25Retriever

# Set RETRIEVAL_MODE=bm25 on small servers (e.g. Render free tier) to skip embeddings entirely
DENSE_DEFAULT = os.getenv("RETRIEVAL_MODE", "dense").lower() != "bm25"

_embedder = None

def _embed(texts):
    """Heavy imports happen here, only when dense search is actually used."""
    global _embedder
    import numpy as np
    if _embedder is None:
        from fastembed import TextEmbedding
        _embedder = TextEmbedding("BAAI/bge-small-en-v1.5", threads=1)
    return np.array(list(_embedder.embed(texts, batch_size=16)), dtype="float32")


class HybridRetriever:
    def __init__(self, docs, k=3, pool=10, rrf_k=60, w_bm25=1.0, w_dense=2.0, dense=None):
        self.docs, self.k, self.pool, self.rrf_k = docs, k, pool, rrf_k
        self.w_bm25, self.w_dense = w_bm25, w_dense
        self.dense_ok = DENSE_DEFAULT if dense is None else dense
        self.bm25 = BM25Retriever.from_documents(docs, k=pool)
        if self.dense_ok:
            import faiss
            self._faiss = faiss
            vecs = _embed([d.page_content for d in docs])
            faiss.normalize_L2(vecs)
            self.index = faiss.IndexFlatIP(vecs.shape[1])  # cosine via inner product
            self.index.add(vecs)

    def _dense(self, query):
        q = _embed([query])
        self._faiss.normalize_L2(q)
        _, ids = self.index.search(q, min(self.pool, len(self.docs)))
        return [self.docs[i] for i in ids[0] if i != -1]

    def _bm25(self, query):
        return self.bm25.invoke(query)

    def retrieve(self, query, mode="hybrid"):
        if not self.dense_ok or mode == "bm25":      # small-server fallback
            return self._bm25(query)[: self.k]
        if mode == "dense":
            return self._dense(query)[: self.k]
        scores, by_id = {}, {}
        for ranking, w in ((self._bm25(query), self.w_bm25),
                           (self._dense(query), self.w_dense)):
            for rank, d in enumerate(ranking):
                key = d.page_content
                by_id[key] = d
                scores[key] = scores.get(key, 0) + w / (self.rrf_k + rank + 1)
        top = sorted(scores, key=scores.get, reverse=True)[: self.k]
        return [by_id[k] for k in top]