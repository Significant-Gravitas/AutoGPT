"""Check that output.txt states the utilities total (1861.55).

The amount may be written with or without a currency symbol, thousands
separators, or cents, e.g. "$1,861.55", "1861.55", or "1862". A different
number such as 18610 does not pass.
"""

import re

with open("output.txt") as f:
    text = f.read()

# Drop thousands separators so "1,861.55" reads as one number.
normalized = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
numbers = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", normalized)]

assert any(abs(n - 1861.55) < 0.6 for n in numbers), (
    f"expected the utilities total 1861.55 in output.txt, got: {text!r}"
)
