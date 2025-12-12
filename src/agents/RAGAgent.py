import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.datasets.LongMemEvalDataset import LongMemEvalInstance
from litellm import embedding


def embed_text(message, embedding_model_name):
    response = embedding(model=embedding_model_name, input=message)
    return response.data[0]["embedding"]


def get_messages_and_embeddings(instance: LongMemEvalInstance, embedding_model_name):
    cache_path = f"data/rag/embeddings_{embedding_model_name.replace('/', '_')}/{instance.question_id}.parquet"
    if os.path.exists(cache_path):
        df = pd.read_parquet(cache_path)
        return df["messages"].tolist(), df["embeddings"].tolist()

    messages = []
    embeddings = []
    for session in tqdm(instance.sessions, desc="Embedding sessions"):
        for message in session.messages:
            messages.append(message)
            embeddings.append(embed_text(f"{message['role']}: {message['content']}", embedding_model_name))

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    pd.DataFrame({"messages": messages, "embeddings": embeddings}).to_parquet(cache_path)
    return messages, embeddings


def retrieve_most_relevant_messages(instance: LongMemEvalInstance, k: int, embedding_model_name):

    question_embedding = embed_text(instance.question, embedding_model_name)
    messages, embeddings = get_messages_and_embeddings(instance, embedding_model_name)

    similarity_scores = np.dot(embeddings, question_embedding)
    most_relevant_messages_indices = np.argsort(similarity_scores)[::-1][:k]
    most_relevant_messages = [messages[i] for i in most_relevant_messages_indices]

    return most_relevant_messages


class RAGAgent:
    def __init__(self, model, embedding_model_name, memory_pipeline):
        self.model = model
        self.embedding_model_name = embedding_model_name
        self.memory = memory_pipeline

    def answer(self, instance: LongMemEvalInstance, user_id="None"):
        user_text = instance.question

        # 1) Ejecutar pipeline de memoria
        self.memory.process_turn(user_id, user_text)

        # 2) Recuperar memorias relevantes
        q_emb = embed_text(instance.question, self.embedding_model_name)
        mem_candidates = self.memory.memory_store.search(user_id, q_emb, top_k=10)

        mem_summaries = [m["summary"] for m in mem_candidates]

        # 3) RAG normal + memorias
        most_relevant_messages = retrieve_most_relevant_messages(instance, 10, self.embedding_model_name)

        prompt = f"""
        You are a helpful assistant that answers a question.

        Long-term memories:
        {mem_summaries}

        Conversation messages:
        {most_relevant_messages}

        The question is: {instance.question}
        """

        answer = self.model.reply([{"role": "user", "content": prompt}])
        return answer
