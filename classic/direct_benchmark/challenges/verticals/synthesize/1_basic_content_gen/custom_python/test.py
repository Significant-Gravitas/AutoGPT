"""Check that the report connects a company to a challenge or trend it answers to."""

# What companies.txt and challenges.txt say
GIVEN = """
Tesla - Electric vehicles, Solar panels, Energy storage
Duolingo - Language learning platform
Beyond Meat - Plant-based meat substitutes
Zoom - Video conferencing software
Ecolife Recycling - Biodegradable products, Eco-friendly packaging
Rising levels of air pollution in major cities.
The decline of linguistic diversity and death of minor languages.
Increased demand for sustainable and eco-friendly products.
The remote work revolution due to global pandemics.
Growing concerns about meat consumption's environmental and ethical implications.
"""

# For each company, words from the challenges and trends that it answers to
ANSWERS_TO = {
    "tesla": ["pollution", "emission", "air quality", "sustainab"],
    "duolingo": ["linguistic", "language diversity", "minor language", "endangered"],
    "beyond meat": ["meat consumption", "environment", "ethical", "sustainab"],
    "zoom": ["remote", "pandemic", "work from home"],
    "ecolife": ["sustainab", "demand"],
}


def get_words(text: str) -> str:
    """The words of a text, without punctuation, list markers and other markup."""
    return " ".join("".join(c if c.isalnum() else " " for c in text.lower()).split())


def test_report() -> None:
    with open("output.txt") as file:
        report = get_words(file.read())
    own_words = report
    for line in GIVEN.strip().splitlines():
        own_words = own_words.replace(get_words(line), "")
    assert any(
        company in report and any(trend in report for trend in trends)
        # One of the two can be a copied line, but copying both is not enough
        and any(name in own_words for name in (company, *trends))
        for company, trends in ANSWERS_TO.items()
    ), "The report does not say which challenge or trend a company answers to"


if __name__ == "__main__":
    test_report()
