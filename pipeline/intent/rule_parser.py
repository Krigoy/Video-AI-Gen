import re
from pipeline.intent.schema import Intent

def parse_rule(prompt: str) -> Intent | None:
    p = prompt.lower()

    match = re.search(r"change (.+?) to (.+)", p)
    if match:
        return Intent(
            action="replace_text",
            target_text=match.group(1).strip(),
            replacement_text=match.group(2).strip(),
            target_object=None,
            constraints=None
        )

    match = re.search(r"stamp (.+?) on (.+)", p)
    if match:
        return Intent(
            action="imprint",
            target_text=None,
            replacement_text=match.group(1).strip(),
            target_object=match.group(2).strip(),
            constraints=None
        )

    return None 