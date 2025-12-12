import time
import numpy as np
import uuid
import math

MAX_MEMORIES_PER_USER = 50
DECAY_LAMBDA = 1e-6   # ajustable (más grande = olvido más rápido)


class MemoryStore:
    def __init__(self):
        """
        In-memory memory store.
        No intelligence: only storage, decay, eviction, retrieval.
        """
        self.memories = []
        self._id_counter = 0

    # -------------------------
    # Utils
    # -------------------------

    def _new_id(self) -> str:
        self._id_counter += 1
        return f"m{self._id_counter}"

    @staticmethod
    def _cosine_similarity(a, b):
        a = np.array(a, dtype=np.float32)
        b = np.array(b, dtype=np.float32)
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    def _effective_relevance(self, memory, now=None):
        """
        priority × exp(-λ × age)
        """
        if now is None:
            now = time.time()

        meta = memory.get("metadata", {})
        priority = float(meta.get("priority", 0.5))
        ts = float(meta.get("timestamp", now))
        age = max(0.0, now - ts)

        decay = math.exp(-DECAY_LAMBDA * age)
        return priority * decay

    # -------------------------
    # Core API
    # -------------------------

    def upsert_from_memory_r1(
        self,
        user_id: str,
        final_summary: str,
        final_embedding,
        merge_with: str | None,
        priority: float,
    ):
        now = time.time()

        # --- MERGE ---
        if merge_with is not None:
            for m in self.memories:
                if m["id"] == merge_with and m["user_id"] == user_id:
                    m["summary"] = final_summary
                    m["embedding"] = np.array(final_embedding, dtype=np.float32)
                    md = m["metadata"]
                    md["priority"] = priority
                    md["timestamp"] = now
                    md.setdefault("merged_count", 0)
                    md["merged_count"] += 1
                    return m["id"]

        # --- INSERT NEW ---
        mem_id = self._new_id()
        memory = {
            "id": mem_id,
            "user_id": user_id,
            "summary": final_summary,
            "embedding": np.array(final_embedding, dtype=np.float32),
            "metadata": {
                "priority": priority,
                "timestamp": now,
                "merged_count": 0,
            },
        }
        self.memories.append(memory)

        # enforce cap
        self._evict_if_needed(user_id)

        return mem_id

    def _evict_if_needed(self, user_id: str):
        user_mems = [m for m in self.memories if m["user_id"] == user_id]
        if len(user_mems) <= MAX_MEMORIES_PER_USER:
            return

        now = time.time()

        # evict lowest effective relevance
        victim = min(
            user_mems,
            key=lambda m: self._effective_relevance(m, now),
        )

        try:
            self.memories.remove(victim)
        except ValueError:
            pass

    # -------------------------
    # Retrieval
    # -------------------------

    def search(self, user_id, embedding, top_k=10):
        embedding = np.array(embedding, dtype=np.float32)
        now = time.time()

        candidates = []
        for m in self.memories:
            if m["user_id"] != user_id:
                continue

            sim = self._cosine_similarity(embedding, m["embedding"])
            rel = self._effective_relevance(m, now)
            score = sim * rel

            candidates.append((score, m))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in candidates[:top_k]]

    # -------------------------
    # Helpers
    # -------------------------

    def dump_user_memories(self, user_id):
        """Debug / inspection helper"""
        return [
            {
                "id": m["id"],
                "summary": m["summary"],
                "priority": m["metadata"]["priority"],
                "timestamp": m["metadata"]["timestamp"],
            }
            for m in self.memories
            if m["user_id"] == user_id
        ]
