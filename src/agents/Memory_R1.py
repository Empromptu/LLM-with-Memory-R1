import json
import numpy as np
from litellm import completion, embedding

SIMILARITY_THRESHOLD = 0.85
LOW_SIMILARITY = 0.6
HIGH_SIMILARITY = 0.95


# ----------------------------
# Embeddings
# ----------------------------

def get_embedding(text, model_name):
    resp = embedding(model=model_name, input=text)
    return resp.data[0]["embedding"]


def cosine_similarity(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


# ----------------------------
# Memory R1
# ----------------------------

class MemoryR1:
    def __init__(self, llm_name, embedding_model):
        self.llm_name = llm_name
        self.embedding_model = embedding_model

    # ------------------------
    # Utils
    # ------------------------

    @staticmethod
    def extract_json_object(text: str) -> str | None:
        if not text:
            return None

        start = text.find("{")
        if start == -1:
            return None

        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        return None

    # ------------------------
    # Compress logic (LLM)
    # ------------------------

    def compress(self, candidate_summary, similar_memories):
        context = "\n".join(
            f"{m['id']}: {m['summary']}"
            for m in similar_memories
        ) or "None"

        prompt = f"""
Return ONLY a valid JSON object.

Schema:
{{
  "final_summary": string,
  "merge_with": string | null,
  "priority": number
}}

Candidate:
{candidate_summary}

Similar Memories:
{context}
"""

        try:
            raw = completion(
                model=self.llm_name,
                temperature=0,
                messages=[
                    {"role": "system", "content": "You are a JSON generator. Output ONLY JSON."},
                    {"role": "user", "content": prompt},
                ],
            )

            if not raw or not getattr(raw, "choices", None):
                raise RuntimeError("Empty LLM response")

            text = raw.choices[0]["message"]["content"]
            json_text = self.extract_json_object(text)
            if not json_text:
                raise RuntimeError("No JSON found")

            out = json.loads(json_text)

            final_summary = str(out.get("final_summary", candidate_summary)).strip()
            final_summary = final_summary or candidate_summary.strip()

            merge_with = out.get("merge_with")
            if not isinstance(merge_with, str):
                merge_with = None

            priority = float(out.get("priority", 0.5))
            priority = max(0.0, min(1.0, priority))

            return final_summary, merge_with, priority

        except Exception:
            # deterministic fallback
            return candidate_summary.strip(), None, 0.5

    # ------------------------
    # Main pipeline step
    # ------------------------

    def process_candidate(self, candidate_summary, memories):
        """
        memories = [{
            "id": str,
            "summary": str,
            "embedding": list[float],
            "metadata": {...}
        }]
        """

        # 1) candidate embedding
        cand_emb = get_embedding(candidate_summary, self.embedding_model)

        # 2) similarity search
        sims = [
            (m, cosine_similarity(cand_emb, m["embedding"]))
            for m in memories
        ]

        best_mem = None
        best_sim = 0.0
        for m, s in sims:
            if s > best_sim:
                best_sim = s
                best_mem = m

        confidence = best_sim

        # --------------------
        # CASE 1: no similarity
        # --------------------
        if best_mem is None or best_sim < LOW_SIMILARITY:
            final_summary = candidate_summary.strip()
            final_emb = get_embedding(final_summary, self.embedding_model)

            return {
                "final_summary": final_summary,
                "final_embedding": final_emb,
                "merge_with": None,
                "priority": 0.5,
                "memory_type": "episodic",
                "confidence": confidence,
            }

        # --------------------
        # CASE 2: auto-merge
        # --------------------
        if best_sim >= HIGH_SIMILARITY:
            meta = best_mem.get("metadata", {})
            priority = float(meta.get("priority", 0.5))
            priority = max(0.0, min(1.0, priority))

            final_summary = best_mem["summary"]
            final_emb = get_embedding(final_summary, self.embedding_model)

            return {
                "final_summary": final_summary,
                "final_embedding": final_emb,
                "merge_with": best_mem["id"],
                "priority": priority,
                "memory_type": "semantic",
                "confidence": confidence,
            }

        # --------------------
        # CASE 3: ambiguous → LLM
        # --------------------
        final_summary, merge_with, priority = self.compress(
            candidate_summary,
            [m for m, _ in sims],
        )

        final_emb = get_embedding(final_summary, self.embedding_model)

        memory_type = "semantic" if merge_with else "episodic"

        return {
            "final_summary": final_summary,
            "final_embedding": final_emb,
            "merge_with": merge_with,
            "priority": priority,
            "memory_type": memory_type,
            "confidence": confidence,
        }
