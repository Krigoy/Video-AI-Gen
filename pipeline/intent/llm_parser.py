import json
from llama_cpp import Llama
from pipeline.intent.schema import Intent

class LLMParser:
    def __init__(self, model_path: str):
        self.llm = Llama(model_path=model_path)

    def parse(self, prompt: str) -> Intent:
        system_prompt = """
You are an intent extraction engine.

Extract structured JSON with fields:
action (replace_text | replace_image | imprint)
target_text
replacement_text
target_object
constraints (list)

Return ONLY valid JSON.
"""

        full_prompt = f"{system_prompt}\nUser: {prompt}\nJSON:"

        output = self.llm(full_prompt, max_tokens=200)
        text = output["choices"][0]["text"]

        data = json.loads(text)

        return Intent(
            action=data.get("action"),
            target_text=data.get("target_text"),
            replacement_text=data.get("replacement_text"),
            target_object=data.get("target_object"),
            constraints=data.get("constraints"),
        )