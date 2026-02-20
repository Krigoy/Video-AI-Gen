from dataclasses import dataclass
from typing import Optional, List

@dataclass
class Intent:
    action: str                      # replace_text | replace_image | imprint
    target_text: Optional[str]
    replacement_text: Optional[str]
    target_object: Optional[str]
    constraints: Optional[List[str]]  # ["exclude_neighbors", "only_sign"]