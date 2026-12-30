from typing import Any

import pytest
from autogpt.agents.prompt_strategies.call_arguments import parse_arguments


@pytest.mark.parametrize(
    "text, arguments",
    [
        (r'filename="main.py")', {"filename": "main.py"}),
        ("""a='x', b="y").""", {"a": "x", "b": "y"}),
        (r'a="x")  # a comment', {"a": "x"}),
        (
            r'"query": "cheap (used) bikes", "limit": 5)',
            {"query": "cheap (used) bikes", "limit": 5},
        ),
        (
            "a=1, b=-1.5, c=true, d=False, e=None, f=#E1)",
            {"a": 1, "b": -1.5, "c": True, "d": False, "e": None, "f": "#E1"},
        ),
        # Code, with everything that needs to be escaped
        (
            r'code="def f(x):\n    print(\"(x)\", end=\"\")\n", x="C:\\dir\\")',
            {"code": 'def f(x):\n    print("(x)", end="")\n', "x": "C:\\dir\\"},
        ),
        # Models don't always do that
        (r"""code="print("hi")")""", {"code": 'print("hi")'}),
        ('code="line 1\nline 2")', {"code": "line 1\nline 2"}),
        (
            'code="""def f():\n    return "a, b=c"\n""")',
            {"code": 'def f():\n    return "a, b=c"\n'},
        ),
        (r'pattern="\d+\.\w")', {"pattern": r"\d+\.\w"}),
        (r'name="caf\u00e9 \ud83d\ude00")', {"name": "café 😀"}),
        # Lists and objects, as JSON or Python, with references to results
        (
            """items=[{"text": "a (b), c]", "n": #E1}, {'done': True}], x="y")""",
            {"items": [{"text": "a (b), c]", "n": "#E1"}, {"done": True}], "x": "y"},
        ),
        ("items=[{'done': true}])", {"items": [{"done": True}]}),
        (")", {}),
        ("", {}),
    ],
)
def test_parse_arguments(text: str, arguments: dict[str, Any]) -> None:
    assert parse_arguments(text) == arguments
