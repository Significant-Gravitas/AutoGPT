"""Check that the report connects a company to a challenge or trend it answers to."""

from pathlib import Path

# For each company, words from the challenges and trends that it answers to
ANSWERS_TO = {
    "tesla": ["pollution", "air quality", "sustainab"],
    "duolingo": ["linguistic", "language diversity", "minor language", "endangered"],
    "beyond meat": ["meat consumption", "environmental", "ethical", "sustainab"],
    "zoom": ["remote", "pandemic", "work from home"],
    "ecolife": ["sustainab", "eco-friendly"],
}


def read_lines(name: str) -> list[str]:
    path = Path(name)
    if not path.exists():
        return []
    return [line.strip().lower() for line in path.read_text().splitlines()]


def test_report() -> None:
    report = read_lines("output.txt")
    assert report, "output.txt is missing or empty"

    given = read_lines("companies.txt") + read_lines("challenges.txt")
    own_words = " ".join(line for line in report if line not in given).split()
    assert len(own_words) >= 5, "The report only copies the two lists"

    text = " ".join(report)
    assert any(
        company in text and any(trend in text for trend in trends)
        for company, trends in ANSWERS_TO.items()
    ), "The report does not say which challenge or trend a company answers to"


if __name__ == "__main__":
    test_report()
