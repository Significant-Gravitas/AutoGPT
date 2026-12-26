"""Check that output.txt has the total spent on utilities, in any number format."""

import re
from pathlib import Path

TOTAL = 1861.55

answers = [path.read_text() for path in Path().rglob("output.txt") if path.is_file()]
# Drop the commas between thousands, to read "1,861.55" as one number
text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", "\n".join(answers))
numbers = [float(number) for number in re.findall(r"\d+(?:\.\d+)?", text)]

# 1861 and 1862 are close enough
assert any(abs(number - TOTAL) < 0.6 for number in numbers), f"{TOTAL} not in {answers}"
