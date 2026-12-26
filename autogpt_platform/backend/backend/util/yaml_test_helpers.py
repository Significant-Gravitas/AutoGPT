"""Shared test inputs for malformed YAML scalars that crash PyYAML with non-YAMLError exceptions."""

# PyYAML's SafeLoader raises non-YAMLError exceptions (such as ValueError or
# IndexError) when constructing these tagged or escaped scalars.
MALFORMED_YAML_SCALARS: tuple[str, ...] = (
    "!!timestamp x",
    "!!bool maybe",
    "!!int ''",
    "!!float ''",
    "!!int '-'",
    r'"\UFFFFFFFF"',
)
