import numpy as np
import faiss
from fastembed import TextEmbedding
from langchain_community.retrievers import BM25Retriever

_embedder = TextEmbedding("BAAI/bge-small-en-v1.5")  # ~130MB, ONNX, no torch

def _embed(texts):
    return np.array(list(_embedder.embed(texts)), dtype="float32")

class HybridRetriever:
    # CHANGE 1: two new arguments, w_bm25 and w_dense
    def __init__(self, docs, k=3, pool=10, rrf_k=60, w_bm25=1.0, w_dense=1.0):
        self.docs, self.k, self.pool, self.rrf_k = docs, k, pool, rrf_k
        self.w_bm25, self.w_dense = w_bm25, w_dense   # CHANGE 1: store them
        self.bm25 = BM25Retriever.from_documents(docs, k=pool)
        vecs = _embed([d.page_content for d in docs])
        faiss.normalize_L2(vecs)
        self.index = faiss.IndexFlatIP(vecs.shape[1])  # cosine via inner product
        self.index.add(vecs)

    def _dense(self, query):
        q = _embed([query]); faiss.normalize_L2(q)
        _, ids = self.index.search(q, min(self.pool, len(self.docs)))
        return [self.docs[i] for i in ids[0] if i != -1]

    def _bm25(self, query):
        return self.bm25.invoke(query)

    def retrieve(self, query, mode="hybrid"):
        if mode == "bm25":  return self._bm25(query)[: self.k]
        if mode == "dense": return self._dense(query)[: self.k]
        scores, by_id = {}, {}
        # CHANGE 2: each ranking now comes with its own weight
        for ranking, w in ((self._bm25(query), self.w_bm25),
                           (self._dense(query), self.w_dense)):
            for rank, d in enumerate(ranking):
                key = d.page_content
                by_id[key] = d
                scores[key] = scores.get(key, 0) + w / (self.rrf_k + rank + 1)  # weighted RRF
        top = sorted(scores, key=scores.get, reverse=True)[: self.k]
        return [by_id[k] for k in top]