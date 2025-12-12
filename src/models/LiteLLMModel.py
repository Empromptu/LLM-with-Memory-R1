import os
from litellm import completion
from src.models.Model import Model

os.environ["GEMINI_API_KEY"] = os.getenv("GEMINI_API_KEY") or "" #busca calave en .env


class LiteLLMModel(Model):
    def __init__(self, name):
        super().__init__(name)
        self.model = name  
    def reply(self, messages, tools=None):
        response = completion(model=self.name, messages=messages)
        return response.choices[0].message.content

