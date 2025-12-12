from .Memory_R1 import MemoryR1, get_embedding
from .MemoryStore import MemoryStore

class MemoryPipeline:
    def __init__(self, llm, embedding_model_name):
        self.llm = llm
        self.embedding_model = embedding_model_name
        self.memory_store = MemoryStore()  
        self.r1 = MemoryR1(llm_name=llm.name, embedding_model=embedding_model_name)
        self._last_summary = {}  # track last summary per user for deduplication


    def process_turn(self, user_id, user_text):
        """
        Procesa cada mensaje del usuario.
        
        Flujo:
        1. Valida que el texto no sea trivial (vacío, muy corto, o duplicado).
        2. Calcula embedding y busca memorias similares.
        3. Usa Memory_R1 para decidir si guardar/mergear (con fallback si falla).
        4. Inserta o mergea la memoria en MemoryStore con upsert_from_memory_r1.
        """

        # Guard 1: ignore empty or non-string text
        if not user_text or not isinstance(user_text, str):
            return

        candidate_summary = user_text.strip()

        # Guard 2: ignore trivial summaries (too short)
        if len(candidate_summary) < 20:
            return

        # Guard 3: avoid inserting identical consecutive summaries
        if self._last_summary.get(user_id) == candidate_summary:
            return

        # 1) Calcular embedding del candidato y buscar memorias similares
        try:
            cand_emb = get_embedding(candidate_summary, self.embedding_model)
        except Exception as e:
            print(f"[MemoryPipeline] Failed to embed candidate: {e}")
            return

        existing = self.memory_store.search(user_id, cand_emb, top_k=5)

        # 2) Memory-R1 decide merge / insert (protect pipeline from errors)
        try:
            decision = self.r1.process_candidate(candidate_summary, existing)
        except Exception as e:
            print(f"[MemoryPipeline] MemoryR1 error, using fallback: {e}")
            decision = {
                "final_summary": candidate_summary,
                "final_embedding": cand_emb,
                "merge_with": None,
                "priority": 0.5,
            }

        # 3) Extract decision fields
        final_summary = decision.get("final_summary", candidate_summary)
        final_emb = decision.get("final_embedding", cand_emb)
        merge_with = decision.get("merge_with")
        priority = float(decision.get("priority", 0.5))

        # 4) Guardar memoria using MemoryStore's explicit API
        try:
            self.memory_store.upsert_from_memory_r1(
                user_id=user_id,
                final_summary=final_summary,
                final_embedding=final_emb,
                merge_with=merge_with,
                priority=priority,
            )
            # track this summary for deduplication
            self._last_summary[user_id] = final_summary
        except Exception as e:
            print(f"[MemoryPipeline] Failed to upsert memory: {e}")
