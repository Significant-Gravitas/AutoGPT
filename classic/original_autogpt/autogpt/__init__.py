import os
import random
import sys

if "pytest" in sys.argv or "pytest" in sys.modules or os.getenv("CI"):
    # Not to stdout, because that belongs to the client in `autogpt acp`
    print("Setting random seed to 42", file=sys.stderr)
    random.seed(42)
