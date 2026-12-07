"""Stage 4B: vector store (ChromaDB; in-memory numpy fallback)."""
import numpy as np


class VectorStore:
    def __init__(self):
        self.backend = "numpy"
        self._col = None
        self._ids, self._mat, self._meta = [], None, []
        try:
            import chromadb
            self._client = chromadb.EphemeralClient()
            self.backend = "chromadb"
        except Exception:
            self._client = None

    def reset(self):
        self._ids, self._mat, self._meta = [], None, []
        if self._client is not None:
            try:
                self._client.delete_collection("code")
            except Exception:
                pass
            self._col = self._client.create_collection("code", metadata={"hnsw:space": "cosine"})

    def add(self, ids, vectors, docs, metas):
        if self._col is not None:
            for i in range(0, len(ids), 200):
                self._col.add(ids=ids[i:i+200], embeddings=[v.tolist() for v in vectors[i:i+200]],
                              documents=docs[i:i+200], metadatas=metas[i:i+200])
        else:
            self._ids, self._meta = list(ids), list(metas)
            self._mat = np.asarray(vectors, dtype="float32")

    def search(self, qvec, k=8):
        """Return [(id, similarity in [0,1])]."""
        if self._col is not None:
            n = self._col.count()
            if not n:
                return []
            r = self._col.query(query_embeddings=[qvec.tolist()], n_results=min(k, n))
            return [(i, max(0.0, 1.0 - d)) for i, d in zip(r["ids"][0], r["distances"][0])]
        if self._mat is None:
            return []
        sims = self._mat @ qvec
        top = np.argsort(-sims)[:k]
        return [(self._ids[i], float(max(0.0, sims[i]))) for i in top]
