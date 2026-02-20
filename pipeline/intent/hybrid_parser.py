from pipeline.intent.rule_parser import parse_rule
from pipeline.intent.llm_parser import LLMParser

class HybridIntentParser:

    def __init__(self, model_path: str):
        self.llm_parser = LLMParser(model_path)

    def parse(self, prompt: str):
        rule_intent = parse_rule(prompt)
        if rule_intent:
            return rule_intent

        return self.llm_parser.parse(prompt)