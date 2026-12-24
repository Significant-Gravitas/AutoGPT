"""Rubric v5 and its two questions, as the offline benchmark measured them
(``v5_rubric.txt`` and ``v5_criteria.json`` are byte copies of its files).
"""

import hashlib
import json
from pathlib import Path
from typing import Any

from typesafe_sdk import Choice, Noul, Score

_HERE = Path(__file__).parent
RUBRIC = (_HERE / "v5_rubric.txt").read_text(encoding="utf-8")
_CRITERIA: dict[str, dict[str, Any]] = json.loads(
    (_HERE / "v5_criteria.json").read_text(encoding="utf-8")
)
# What the two files say, so an edit to either is a deliberate one.
RUBRIC_SHA256 = hashlib.sha256(
    (RUBRIC + json.dumps(_CRITERIA, sort_keys=True)).encode("utf-8")
).hexdigest()
# Jev answers the two questions, so it reads the rubric without its reply format.
JEV_RUBRIC = RUBRIC.split("Reply with exactly")[0].strip()
JEV_QUESTIONS: dict[str, Choice | Score | Noul] = {
    name: Choice(instructions=question["instructions"], criteria=question["criteria"])
    for name, question in _CRITERIA.items()
}
