#!/usr/bin/env python3
"""
Block Documentation Generator

Generates markdown documentation for all blocks from code introspection.
Preserves manually-written content between marker comments.

Usage:
    # Generate all docs
    poetry run python scripts/generate_block_docs.py

    # Check mode for CI (exits 1 if stale)
    poetry run python scripts/generate_block_docs.py --check

    # Verbose output
    poetry run python scripts/generate_block_docs.py -v

    # Carry hand-written prose over to a renamed block
    poetry run python scripts/generate_block_docs.py \\
        --rekey "All Quiet Incident Trigger=AllQuiet Incident Trigger"
"""

import argparse
import inspect
import logging
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Type

import yaml

if TYPE_CHECKING:
    from backend.blocks._base import AnyBlockSchema

# Add backend to path for imports
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

# Imported after the sys.path insert above so the backend package resolves.
from backend.util.docs import make_doc_url  # noqa: E402

logger = logging.getLogger(__name__)

# Default output directory relative to repo root
DEFAULT_OUTPUT_DIR = (
    Path(__file__).parent.parent.parent.parent
    / "docs"
    / "integrations"
    / "block-integrations"
)

HOW_IT_WORKS_PLACEHOLDER = "_Add technical explanation here._"
USE_CASE_PLACEHOLDER = "_Add practical use case examples here._"
FILE_DESCRIPTION_PLACEHOLDER = "_Add a description of this category of blocks._"
PLACEHOLDER_TEXTS = frozenset(
    {HOW_IT_WORKS_PLACEHOLDER, USE_CASE_PLACEHOLDER, FILE_DESCRIPTION_PLACEHOLDER}
)

# Manual keys owned by the file as a whole rather than by a single block heading.
FILE_LEVEL_MANUAL_KEYS = frozenset({"file_description", "additional_content"})


@dataclass
class FieldDoc:
    """Documentation for a single input/output field."""

    name: str
    description: str
    type_str: str
    required: bool
    default: Any = None
    advanced: bool = False
    hidden: bool = False
    placeholder: str | None = None


@dataclass
class BlockDoc:
    """Documentation data extracted from a block."""

    id: str
    name: str
    class_name: str
    description: str
    categories: list[str]
    category_descriptions: dict[str, str]
    inputs: list[FieldDoc]
    outputs: list[FieldDoc]
    block_type: str
    source_file: str
    contributors: list[str] = field(default_factory=list)


# Category to human-readable name mapping
CATEGORY_DISPLAY_NAMES = {
    "AI": "AI and Language Models",
    "BASIC": "Basic Operations",
    "TEXT": "Text Processing",
    "SEARCH": "Search and Information Retrieval",
    "SOCIAL": "Social Media and Content",
    "DEVELOPER_TOOLS": "Developer Tools",
    "DATA": "Data Processing",
    "LOGIC": "Logic and Control Flow",
    "COMMUNICATION": "Communication",
    "INPUT": "Input/Output",
    "OUTPUT": "Input/Output",
    "MULTIMEDIA": "Media Generation",
    "PRODUCTIVITY": "Productivity",
    "HARDWARE": "Hardware",
    "AGENT": "Agent Integration",
    "CRM": "CRM Services",
    "SAFETY": "AI Safety",
    "ISSUE_TRACKING": "Issue Tracking",
    "MARKETING": "Marketing",
}

# Category to doc file mapping (for grouping related blocks)
CATEGORY_FILE_MAP = {
    "BASIC": "basic",
    "TEXT": "text",
    "AI": "llm",
    "SEARCH": "search",
    "DATA": "data",
    "LOGIC": "logic",
    "COMMUNICATION": "communication",
    "MULTIMEDIA": "multimedia",
    "PRODUCTIVITY": "productivity",
}

# Doc file or folder -> (service name, slug) of the service's agpt.co/integrations
# page. A file key wins over its folder's key; None means the file gets no link.
INTEGRATION_PAGES: dict[str, tuple[str, str] | None] = {
    "agent_mail/": ("AgentMail", "agentmail"),
    "airtable/": ("Airtable", "airtable"),
    "allquiet/": ("All Quiet", "allquiet"),
    "anysearch/": ("AnySearch", "anysearch"),
    "contextdev/": ("Context.dev", "contextdev"),
    "apollo/": ("Apollo.io", "apollo"),
    "ayrshare/post_to_instagram.md": ("Instagram", "instagram"),
    "ayrshare/post_to_linkedin.md": ("LinkedIn", "linkedin"),
    "ayrshare/post_to_tiktok.md": ("TikTok", "tiktok"),
    "ayrshare/post_to_x.md": ("X (Twitter)", "x"),
    "ayrshare/post_to_youtube.md": ("YouTube", "youtube"),
    "baas/": ("Meeting BaaS", "meeting-baas"),
    "bannerbear/": ("Bannerbear", "bannerbear"),
    "compass/": ("Compass", "compass"),
    "conductor/": ("Conductor", "conductor"),
    "dataforb2b/": ("DataForB2B", "dataforb2b"),
    "dataforseo/": ("DataForSEO", "dataforseo"),
    "discord/": ("Discord", "discord"),
    "enrichlayer/": ("Enrich Layer", "enrich-layer"),
    "exa/": ("Exa", "exa"),
    "fal/": ("fal", "fal"),
    "firecrawl/": ("Firecrawl", "firecrawl"),
    "generic_webhook/": ("Webhooks", "webhooks"),
    "github/": ("GitHub", "github"),
    "github/checks.md": None,
    "google/calendar.md": ("Google Calendar", "google-calendar"),
    "google/docs.md": ("Google Docs", "google-docs"),
    "google/gmail.md": ("Gmail", "gmail"),
    "google/sheets.md": ("Google Sheets", "google-sheets"),
    "hacker_news/": ("Hacker News", "hacker-news"),
    "hubspot/": ("HubSpot", "hubspot"),
    "jina/": ("Jina AI", "jina"),
    "linear/": ("Linear", "linear"),
    "mcp/": ("MCP servers", "mcp"),
    "notion/": ("Notion", "notion"),
    "nvidia/": ("NVIDIA", "nvidia"),
    "parallel/": ("Parallel", "parallel"),
    "replicate/": ("Replicate", "replicate"),
    "rmfg/": ("RMFG", "rmfg"),
    "slack/": ("Slack", "slack"),
    "slant3d/": ("Slant 3D", "slant3d"),
    "smartlead/": ("Smartlead", "smartlead"),
    "stagehand/": ("Stagehand", "stagehand"),
    "stripe/": ("Stripe", "stripe"),
    "stripe_link/": ("Link by Stripe", "stripe-link"),
    "tavily/": ("Tavily", "tavily"),
    "telegram/": ("Telegram", "telegram"),
    "todoist/": ("Todoist", "todoist"),
    "treg/": ("Treg", "treg"),
    "twitter/": ("X (Twitter)", "x"),
    "typesafe/": ("TypeSafe", "typesafe"),
    "video/narration.md": ("ElevenLabs", "elevenlabs"),
    "wolfram/": ("Wolfram|Alpha", "wolfram-alpha"),
    "zerobounce/": ("ZeroBounce", "zerobounce"),
}


def class_name_to_display_name(class_name: str) -> str:
    """Convert BlockClassName to 'Block Class Name'."""
    from backend.util.text import _CAMELCASE_EXCEPTIONS

    # Remove 'Block' suffix (only at the end, not all occurrences)
    name = class_name.removesuffix("Block")
    # Insert space before capitals
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    # Handle consecutive capitals (e.g., 'HTTPRequest' -> 'HTTP Request')
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", name)
    name = name.strip()
    # Restore brand names that shouldn't be split
    for split_form, brand in _CAMELCASE_EXCEPTIONS.items():
        name = name.replace(split_form, brand)
    return name


def type_to_readable(type_schema: dict[str, Any] | Any) -> str:
    """Convert JSON schema type to human-readable string."""
    if not isinstance(type_schema, dict):
        return str(type_schema) if type_schema else "Any"

    if "anyOf" in type_schema:
        # Union type - show options
        any_of = type_schema["anyOf"]
        if not isinstance(any_of, list):
            return "Any"
        options = []
        for opt in any_of:
            if isinstance(opt, dict) and opt.get("type") == "null":
                continue
            options.append(type_to_readable(opt))
        if not options:
            return "None"
        if len(options) == 1:
            return options[0]
        return " | ".join(options)

    if "allOf" in type_schema:
        all_of = type_schema["allOf"]
        if not isinstance(all_of, list) or not all_of:
            return "Any"
        return type_to_readable(all_of[0])

    schema_type = type_schema.get("type")

    if schema_type == "array":
        items = type_schema.get("items", {})
        item_type = type_to_readable(items)
        return f"List[{item_type}]"

    if schema_type == "object":
        if "additionalProperties" in type_schema:
            additional_props = type_schema["additionalProperties"]
            # additionalProperties: true means any value type is allowed
            if additional_props is True:
                return "Dict[str, Any]"
            value_type = type_to_readable(additional_props)
            return f"Dict[str, {value_type}]"
        # Check if it's a specific model
        title = type_schema.get("title", "Object")
        return title

    if schema_type == "string":
        if "enum" in type_schema:
            return " | ".join(f'"{v}"' for v in type_schema["enum"])
        if "format" in type_schema:
            return f"str ({type_schema['format']})"
        return "str"

    if schema_type == "integer":
        return "int"

    if schema_type == "number":
        return "float"

    if schema_type == "boolean":
        return "bool"

    if schema_type == "null":
        return "None"

    # Fallback
    return type_schema.get("title", schema_type or "Any")


def safe_get(d: Any, key: str, default: Any = None) -> Any:
    """Safely get a value from a dict-like object."""
    if isinstance(d, dict):
        return d.get(key, default)
    return default


def file_path_to_title(file_path: str) -> str:
    """Convert file path to a readable title.

    Examples:
        "github/issues.md" -> "GitHub Issues"
        "basic.md" -> "Basic"
        "llm.md" -> "LLM"
        "google/sheets.md" -> "Google Sheets"
    """
    # Special case replacements (applied after title casing)
    TITLE_FIXES = {
        "Llm": "LLM",
        "Github": "GitHub",
        "Callrail": "CallRail",
        "Shipstation": "ShipStation",
        "Api": "API",
        "Ai": "AI",
        "Oauth": "OAuth",
        "Url": "URL",
        "Ci": "CI",
        "Pr": "PR",
        "Gmb": "GMB",  # Google My Business
        "Mpp": "MPP",  # Machine Payments Protocol
        "Hubspot": "HubSpot",
        "Allquiet": "All Quiet",
        "Anysearch": "AnySearch",
        "Contextdev": "Context.dev",
        "Heygen": "HeyGen",
        "Linkedin": "LinkedIn",
        "Tiktok": "TikTok",
        "Youtube": "YouTube",
        "Dataforb2B": "DataForB2B",  # str.title() key across the digit boundary
        "Sandbox Co In": "Sandbox.co.in",  # a whole folder name, not a word
        "Gst": "GST",
        "Gstin": "GSTIN",
        "Pan": "PAN",
    }

    def apply_fixes(text: str) -> str:
        if text in TITLE_FIXES:
            return TITLE_FIXES[text]
        # Split into words, fix each word, rejoin
        words = text.split()
        fixed_words = [TITLE_FIXES.get(word, word) for word in words]
        return " ".join(fixed_words)

    path = Path(file_path)
    name = path.stem  # e.g., "issues" or "sheets"

    # Get parent dir if exists
    parent = path.parent.name if path.parent.name != "." else None

    # Title case and apply fixes
    if parent:
        parent_title = apply_fixes(parent.replace("_", " ").title())
        name_title = apply_fixes(name.replace("_", " ").title())
        return f"{parent_title} {name_title}"
    return apply_fixes(name.replace("_", " ").title())


def extract_block_doc(block_cls: Type["AnyBlockSchema"]) -> BlockDoc:
    """Extract documentation data from a block class."""
    block = block_cls()

    # Get source file
    try:
        source_file = inspect.getfile(block_cls)
        # Make relative to blocks directory
        blocks_dir = Path(source_file).parent
        while blocks_dir.name != "blocks" and blocks_dir.parent != blocks_dir:
            blocks_dir = blocks_dir.parent
        source_file = str(Path(source_file).relative_to(blocks_dir.parent))
    except (TypeError, ValueError):
        source_file = "unknown"

    # Extract input fields
    input_schema = block.input_schema.jsonschema()
    input_properties = safe_get(input_schema, "properties", {})
    if not isinstance(input_properties, dict):
        input_properties = {}
    required_raw = safe_get(input_schema, "required", [])
    # Handle edge cases where required might not be a list
    if isinstance(required_raw, (list, set, tuple)):
        required_inputs = set(required_raw)
    else:
        required_inputs = set()

    inputs = []
    for field_name, field_schema in input_properties.items():
        if not isinstance(field_schema, dict):
            continue
        # Skip credentials fields in docs (they're auto-handled)
        if "credentials" in field_name.lower():
            continue

        inputs.append(
            FieldDoc(
                name=field_name,
                description=safe_get(field_schema, "description", ""),
                type_str=type_to_readable(field_schema),
                required=field_name in required_inputs,
                default=safe_get(field_schema, "default"),
                advanced=safe_get(field_schema, "advanced", False) or False,
                hidden=safe_get(field_schema, "hidden", False) or False,
                placeholder=safe_get(field_schema, "placeholder"),
            )
        )

    # Extract output fields
    output_schema = block.output_schema.jsonschema()
    output_properties = safe_get(output_schema, "properties", {})
    if not isinstance(output_properties, dict):
        output_properties = {}

    outputs = []
    for field_name, field_schema in output_properties.items():
        if not isinstance(field_schema, dict):
            continue
        outputs.append(
            FieldDoc(
                name=field_name,
                description=safe_get(field_schema, "description", ""),
                type_str=type_to_readable(field_schema),
                required=True,  # Outputs are always produced
                hidden=safe_get(field_schema, "hidden", False) or False,
            )
        )

    # Get category info (sort for deterministic ordering since it's a set)
    categories = []
    category_descriptions = {}
    for cat in sorted(block.categories, key=lambda c: c.name):
        categories.append(cat.name)
        category_descriptions[cat.name] = cat.value

    # Get contributors
    contributors = []
    for contrib in block.contributors:
        contributors.append(contrib.name if hasattr(contrib, "name") else str(contrib))

    return BlockDoc(
        id=block.id,
        name=class_name_to_display_name(block.name),
        class_name=block.name,
        description=block.description,
        categories=categories,
        category_descriptions=category_descriptions,
        inputs=inputs,
        outputs=outputs,
        block_type=block.block_type.value,
        source_file=source_file,
        contributors=contributors,
    )


def generate_anchor(name: str) -> str:
    """Generate markdown anchor from block name."""
    return name.lower().replace(" ", "-").replace("(", "").replace(")", "")


def extract_manual_content(existing_content: str) -> dict[str, str]:
    """Extract content between MANUAL markers from existing file."""
    manual_sections = {}

    # Pattern: <!-- MANUAL: section_name -->content<!-- END MANUAL -->
    pattern = r"<!-- MANUAL: (\w+) -->\s*(.*?)\s*<!-- END MANUAL -->"
    matches = re.findall(pattern, existing_content, re.DOTALL)

    for section_name, content in matches:
        manual_sections[section_name] = content.strip()

    return manual_sections


def split_frontmatter(existing_content: str) -> tuple[str, str]:
    """Split off the page's YAML frontmatter (its GitBook description), kept as written."""
    match = re.match(r"---\n.*?\n---\n", existing_content, re.DOTALL)
    if not match:
        return "", existing_content
    return match.group(0) + "\n", existing_content[match.end() :].lstrip("\n")


def description_frontmatter(file_description: str) -> str:
    """Frontmatter whose hidden description is the file description's first sentence."""
    text = " ".join(file_description.split())
    first_sentence = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)[0]
    fields = {
        "description": first_sentence,
        "layout": {"description": {"visible": False}},
    }
    dumped = yaml.safe_dump(fields, allow_unicode=True, width=sys.maxsize)
    return f"---\n{dumped}---\n\n"


def description_problem(frontmatter: str) -> tuple[str, str] | None:
    """Why a page has no usable description, as (label, hint), or None if it has one."""
    if not frontmatter:
        return (
            "NO DESCRIPTION",
            "Write the page's file description (its MANUAL file_description section), "
            "then run the generator to add a description from it",
        )
    try:
        fields = next(yaml.safe_load_all(frontmatter), None)
    except (yaml.YAMLError, ValueError) as e:
        first_line = str(e).splitlines()[0] if str(e) else type(e).__name__
        return ("INVALID FRONTMATTER", f"Fix the page's YAML frontmatter: {first_line}")
    description = fields.get("description") if isinstance(fields, dict) else None
    if not isinstance(description, str) or not description.strip():
        return ("NO DESCRIPTION", "Add a description: line to the page's frontmatter")
    return None


def integration_link(file_path: str) -> str | None:
    """Link to the agpt.co integration page of the service a doc file covers."""
    folder = file_path.rpartition("/")[0] + "/"
    page = INTEGRATION_PAGES.get(file_path, INTEGRATION_PAGES.get(folder))
    if page is None:
        return None
    name, slug = page
    return f"[{name} on AutoGPT](https://agpt.co/integrations/{slug}/)"


def generate_block_markdown(
    block: BlockDoc,
    manual_content: dict[str, str] | None = None,
) -> str:
    """Generate markdown documentation for a single block."""
    manual_content = manual_content or {}
    lines = []

    # All blocks use ## heading, sections use ### (consistent siblings)
    lines.append(f"## {block.name}")
    lines.append("")

    # What it is (full description)
    lines.append("### What it is")
    lines.append(block.description or "No description available.")
    lines.append("")

    # How it works (manual section)
    lines.append("### How it works")
    how_it_works = manual_content.get("how_it_works", HOW_IT_WORKS_PLACEHOLDER)
    lines.append("<!-- MANUAL: how_it_works -->")
    lines.append(how_it_works)
    lines.append("<!-- END MANUAL -->")
    lines.append("")

    # Inputs table (auto-generated)
    visible_inputs = [f for f in block.inputs if not f.hidden]
    if visible_inputs:
        lines.append("### Inputs")
        lines.append("")
        lines.append("| Input | Description | Type | Required |")
        lines.append("|-------|-------------|------|----------|")
        for inp in visible_inputs:
            required = "Yes" if inp.required else "No"
            desc = inp.description or "-"
            type_str = inp.type_str or "-"
            # Normalize newlines and escape pipes for valid table syntax
            desc = desc.replace("\n", " ").replace("|", "\\|")
            type_str = type_str.replace("|", "\\|")
            lines.append(f"| {inp.name} | {desc} | {type_str} | {required} |")
        lines.append("")

    # Outputs table (auto-generated)
    visible_outputs = [f for f in block.outputs if not f.hidden]
    if visible_outputs:
        lines.append("### Outputs")
        lines.append("")
        lines.append("| Output | Description | Type |")
        lines.append("|--------|-------------|------|")
        for out in visible_outputs:
            desc = out.description or "-"
            type_str = out.type_str or "-"
            # Normalize newlines and escape pipes for valid table syntax
            desc = desc.replace("\n", " ").replace("|", "\\|")
            type_str = type_str.replace("|", "\\|")
            lines.append(f"| {out.name} | {desc} | {type_str} |")
        lines.append("")

    # Possible use case (manual section)
    lines.append("### Possible use case")
    use_case = manual_content.get("use_case", USE_CASE_PLACEHOLDER)
    lines.append("<!-- MANUAL: use_case -->")
    lines.append(use_case)
    lines.append("<!-- END MANUAL -->")
    lines.append("")

    # Optional per-block extras (only include if has content)
    extras = manual_content.get("extras", "")
    if extras:
        lines.append("<!-- MANUAL: extras -->")
        lines.append(extras)
        lines.append("<!-- END MANUAL -->")
        lines.append("")

    lines.append("---")
    lines.append("")

    return "\n".join(lines)


def get_block_file_mapping(blocks: list[BlockDoc]) -> dict[str, list[BlockDoc]]:
    """
    Map blocks to their documentation files.

    Returns dict of {relative_file_path: [blocks]}
    """
    file_mapping = defaultdict(list)

    for block in blocks:
        # Determine file path based on source file or category
        source_path = Path(block.source_file)

        # If source is in a subdirectory (e.g., google/gmail.py), use that structure
        if len(source_path.parts) > 2:  # blocks/subdir/file.py
            subdir = source_path.parts[1]  # e.g., "google"
            # Use the Python filename as the md filename
            md_file = source_path.stem + ".md"  # e.g., "gmail.md"
            file_path = f"{subdir}/{md_file}"
        else:
            # Use category-based grouping for top-level blocks
            primary_category = block.categories[0] if block.categories else "BASIC"
            file_name = CATEGORY_FILE_MAP.get(primary_category, "misc")
            file_path = f"{file_name}.md"

        file_mapping[file_path].append(block)

    return dict(file_mapping)


def generate_overview_table(blocks: list[BlockDoc], block_dir_prefix: str = "") -> str:
    """Generate the overview table markdown (blocks.md).

    Args:
        blocks: List of block documentation objects
        block_dir_prefix: Prefix for block file links (e.g., "block-integrations/")
    """
    lines = []

    # GitBook YAML frontmatter
    lines.append("---")
    lines.append(
        "description: A list of every AutoGPT block, grouped by what it does, with a one-line summary of each and a link to its inputs, outputs and use cases."
    )
    lines.append("layout:")
    lines.append("  width: default")
    lines.append("  title:")
    lines.append("    visible: true")
    lines.append("  description:")
    lines.append("    visible: false")
    lines.append("  tableOfContents:")
    lines.append("    visible: false")
    lines.append("  outline:")
    lines.append("    visible: true")
    lines.append("  pagination:")
    lines.append("    visible: true")
    lines.append("  metadata:")
    lines.append("    visible: true")
    lines.append("---")
    lines.append("")

    lines.append("# AutoGPT Blocks Overview")
    lines.append("")
    lines.append(
        'AutoGPT uses a modular approach with various "blocks" to handle different tasks. These blocks are the building blocks of AutoGPT workflows, allowing users to create complex automations by combining simple, specialized components.'
    )
    lines.append("")
    lines.append('{% hint style="info" %}')
    lines.append("**Creating Your Own Blocks**")
    lines.append("")
    lines.append("Want to create your own custom blocks? Check out our guides:")
    lines.append("")
    # Build public doc URLs via the shared helper so the host/shape can't drift
    # from the copilot docs tools (see backend/util/docs.py).
    lines.append(
        f"* [Build your own Blocks]({make_doc_url('platform/new_blocks.md')}) - Step-by-step tutorial with examples"
    )
    lines.append(
        f"* [Block SDK Guide]({make_doc_url('platform/block-sdk-guide.md')}) - Advanced SDK patterns with OAuth, webhooks, and provider configuration"
    )
    lines.append("{% endhint %}")
    lines.append("")
    lines.append(
        "Below is a comprehensive list of all available blocks, categorized by their primary function. Click on any block name to view its detailed documentation."
    )
    lines.append("")

    # Group blocks by category
    by_category = defaultdict[str, list[BlockDoc]](list)
    for block in blocks:
        primary_cat = block.categories[0] if block.categories else "BASIC"
        by_category[primary_cat].append(block)

    # Sort categories
    category_order = [
        "BASIC",
        "DATA",
        "TEXT",
        "AI",
        "SEARCH",
        "SOCIAL",
        "COMMUNICATION",
        "DEVELOPER_TOOLS",
        "MULTIMEDIA",
        "PRODUCTIVITY",
        "LOGIC",
        "INPUT",
        "OUTPUT",
        "AGENT",
        "CRM",
        "SAFETY",
        "ISSUE_TRACKING",
        "HARDWARE",
        "MARKETING",
    ]

    # Track emitted display names to avoid duplicate headers
    # (e.g., INPUT and OUTPUT both map to "Input/Output")
    emitted_display_names: set[str] = set()

    for category in category_order:
        if category not in by_category:
            continue

        display_name = CATEGORY_DISPLAY_NAMES.get(category, category)

        # Collect all blocks for this display name (may span multiple categories)
        if display_name in emitted_display_names:
            # Already emitted header, just add rows to existing table
            # Find the position before the last empty line and insert rows
            cat_blocks = sorted(by_category[category], key=lambda b: b.name)
            # Remove the trailing empty line, add rows, then re-add empty line
            lines.pop()
            for block in cat_blocks:
                file_mapping = get_block_file_mapping([block])
                file_path = list(file_mapping.keys())[0]
                anchor = generate_anchor(block.name)
                short_desc = (
                    block.description.split(".")[0]
                    if block.description
                    else "No description"
                )
                short_desc = short_desc.replace("\n", " ").replace("|", "\\|")
                link_path = f"{block_dir_prefix}{file_path}"
                lines.append(f"| [{block.name}]({link_path}#{anchor}) | {short_desc} |")
            lines.append("")
            continue

        emitted_display_names.add(display_name)
        cat_blocks = sorted(by_category[category], key=lambda b: b.name)

        lines.append(f"## {display_name}")
        lines.append("")
        lines.append("| Block Name | Description |")
        lines.append("|------------|-------------|")

        for block in cat_blocks:
            # Determine link path
            file_mapping = get_block_file_mapping([block])
            file_path = list(file_mapping.keys())[0]
            anchor = generate_anchor(block.name)

            # Short description (first sentence)
            short_desc = (
                block.description.split(".")[0]
                if block.description
                else "No description"
            )
            short_desc = short_desc.replace("\n", " ").replace("|", "\\|")

            link_path = f"{block_dir_prefix}{file_path}"
            lines.append(f"| [{block.name}]({link_path}#{anchor}) | {short_desc} |")

        lines.append("")

    return "\n".join(lines)


def generate_summary_md(
    blocks: list[BlockDoc], root_dir: Path, block_dir_prefix: str = ""
) -> str:
    """Generate SUMMARY.md for GitBook navigation.

    Args:
        blocks: List of block documentation objects
        root_dir: The root docs directory (e.g., docs/integrations/)
        block_dir_prefix: Prefix for block file links (e.g., "block-integrations/")
    """
    lines = []
    lines.append("# Table of contents")
    lines.append("")
    lines.append("* [AutoGPT Blocks Overview](README.md)")
    lines.append("")

    # Check for guides/ directory at the root level (docs/integrations/guides/)
    guides_dir = root_dir / "guides"
    if guides_dir.exists():
        lines.append("## Guides")
        lines.append("")
        for guide_file in sorted(guides_dir.glob("*.md")):
            # Use just the file name for title (replace hyphens/underscores with spaces)
            title = file_path_to_title(guide_file.stem.replace("-", "_") + ".md")
            lines.append(f"* [{title}](guides/{guide_file.name})")
        lines.append("")

    lines.append("## Block Integrations")
    lines.append("")

    file_mapping = get_block_file_mapping(blocks)
    for file_path in sorted(file_mapping.keys()):
        title = file_path_to_title(file_path)
        link_path = f"{block_dir_prefix}{file_path}"
        lines.append(f"* [{title}]({link_path})")

    lines.append("")

    return "\n".join(lines)


def load_all_blocks_for_docs() -> list[BlockDoc]:
    """Load every block and extract documentation. The docs describe each
    block whatever the machine generating them has configured: an OAuth-only
    provider's blocks are documented without its client id and secret."""
    from backend.blocks import load_every_block

    block_classes = load_every_block()
    blocks = []

    for _block_id, block_cls in block_classes.items():
        try:
            block_doc = extract_block_doc(block_cls)
            blocks.append(block_doc)
        except Exception as e:
            logger.warning(f"Failed to extract docs for {block_cls.__name__}: {e}")

    return blocks


def write_block_docs(
    output_dir: Path,
    blocks: list[BlockDoc],
    verbose: bool = False,
    rename_map: dict[str, str] | None = None,
    allow_orphaned_manual: bool = False,
) -> dict[str, str]:
    """
    Write block documentation files.

    Raises OrphanedManualContentError if any file holds manual prose that no block
    claims, so a rename cannot silently overwrite it.

    Returns dict of {file_path: content} for all generated files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    file_mapping = get_block_file_mapping(blocks)

    # Checked across every file before writing any, so a refusal leaves the docs intact.
    orphans = collect_orphaned_manual_sections(output_dir, file_mapping, rename_map)
    if orphans and not allow_orphaned_manual:
        raise OrphanedManualContentError(orphans)

    generated_files = {}

    for file_path, file_blocks in file_mapping.items():
        full_path = output_dir / file_path

        # Create subdirectories if needed
        full_path.parent.mkdir(parents=True, exist_ok=True)

        # Load existing content for manual section preservation
        existing_content = ""
        if full_path.exists():
            existing_content = full_path.read_text(encoding="utf-8")
        frontmatter, existing_content = split_frontmatter(existing_content)

        # Always generate title from file path (with fixes applied)
        file_title = file_path_to_title(file_path)

        # Extract existing file description if present (preserve manual content)
        file_header_pattern = (
            r"^# .+?\n<!-- MANUAL: file_description -->\n(.*?)\n<!-- END MANUAL -->"
        )
        file_header_match = re.search(file_header_pattern, existing_content, re.DOTALL)

        if file_header_match:
            file_description = file_header_match.group(1)
        else:
            file_description = FILE_DESCRIPTION_PLACEHOLDER
        if not frontmatter and file_description != FILE_DESCRIPTION_PLACEHOLDER:
            frontmatter = description_frontmatter(file_description)

        # Generate file header
        file_header = f"# {file_title}\n"
        file_header += "<!-- MANUAL: file_description -->\n"
        file_header += f"{file_description}\n"
        file_header += "<!-- END MANUAL -->\n"
        link = integration_link(file_path)
        if link:
            file_header += f"\n{link}\n"

        # Generate content for each block
        content_parts = []
        for block in sorted(file_blocks, key=lambda b: b.name):
            manual_content = find_block_manual_content(
                existing_content, block.name, rename_map
            )
            content_parts.append(
                generate_block_markdown(
                    block,
                    manual_content,
                )
            )

        # Add file-level additional_content section if present
        file_additional = extract_manual_content(existing_content).get(
            "additional_content", ""
        )
        if file_additional:
            content_parts.append("<!-- MANUAL: additional_content -->")
            content_parts.append(file_additional)
            content_parts.append("<!-- END MANUAL -->")
            content_parts.append("")

        full_content = frontmatter + file_header + "\n" + "\n".join(content_parts)
        generated_files[str(file_path)] = full_content

        if verbose:
            print(f"  Writing {file_path} ({len(file_blocks)} blocks)")

        full_path.write_text(full_content, encoding="utf-8")

    # Generate overview file at the parent directory (docs/integrations/)
    # with links prefixed to point into block-integrations/
    root_dir = output_dir.parent
    block_dir_name = output_dir.name  # "block-integrations"
    block_dir_prefix = f"{block_dir_name}/"

    overview_content = generate_overview_table(blocks, block_dir_prefix)
    overview_path = root_dir / "README.md"
    generated_files["README.md"] = overview_content
    overview_path.write_text(overview_content, encoding="utf-8")

    if verbose:
        print("  Writing README.md (overview) to parent directory")

    # Generate SUMMARY.md for GitBook navigation at the parent directory
    summary_content = generate_summary_md(blocks, root_dir, block_dir_prefix)
    summary_path = root_dir / "SUMMARY.md"
    generated_files["SUMMARY.md"] = summary_content
    summary_path.write_text(summary_content, encoding="utf-8")

    if verbose:
        print("  Writing SUMMARY.md (navigation) to parent directory")

    return generated_files


def check_docs_in_sync(
    output_dir: Path,
    blocks: list[BlockDoc],
    rename_map: dict[str, str] | None = None,
) -> bool:
    """
    Check if generated docs match existing docs.

    Returns True if in sync, False otherwise.
    """
    output_dir = Path(output_dir)
    file_mapping = get_block_file_mapping(blocks)

    all_match = True
    out_of_sync_details: list[tuple[str, list[str]]] = []
    orphans = collect_orphaned_manual_sections(output_dir, file_mapping, rename_map)

    for file_path, file_blocks in file_mapping.items():
        full_path = output_dir / file_path

        if not full_path.exists():
            block_names = [b.name for b in sorted(file_blocks, key=lambda b: b.name)]
            print(f"MISSING: {file_path}")
            print(f"  Blocks: {', '.join(block_names)}")
            out_of_sync_details.append((file_path, block_names))
            all_match = False
            continue

        existing_content = full_path.read_text(encoding="utf-8")
        frontmatter, existing_content = split_frontmatter(existing_content)
        problem = description_problem(frontmatter)
        if problem:
            label, hint = problem
            print(f"{label}: {file_path}")
            print(f"  {hint}")
            all_match = False

        # Always generate title from file path (with fixes applied)
        file_title = file_path_to_title(file_path)

        # Extract existing file description if present (preserve manual content)
        file_header_pattern = (
            r"^# .+?\n<!-- MANUAL: file_description -->\n(.*?)\n<!-- END MANUAL -->"
        )
        file_header_match = re.search(file_header_pattern, existing_content, re.DOTALL)

        if file_header_match:
            file_description = file_header_match.group(1)
        else:
            file_description = FILE_DESCRIPTION_PLACEHOLDER

        # Generate expected file header
        file_header = f"# {file_title}\n"
        file_header += "<!-- MANUAL: file_description -->\n"
        file_header += f"{file_description}\n"
        file_header += "<!-- END MANUAL -->\n"
        link = integration_link(file_path)
        if link:
            file_header += f"\n{link}\n"

        # Extract manual content from existing file
        manual_sections_by_block = {
            block.name: find_block_manual_content(
                existing_content, block.name, rename_map
            )
            for block in file_blocks
        }

        # Generate expected content and check each block individually
        content_parts = []
        mismatched_blocks = []
        for block in sorted(file_blocks, key=lambda b: b.name):
            manual_content = manual_sections_by_block.get(block.name, {})
            expected_block_content = generate_block_markdown(
                block,
                manual_content,
            )
            content_parts.append(expected_block_content)

            # Check if this specific block's section exists and matches
            # Include the --- separator to match generate_block_markdown output
            block_pattern = rf"(?:^|\n)(## {re.escape(block.name)}\s*\n.*?\n---\n)"
            block_match = re.search(block_pattern, existing_content, re.DOTALL)
            if not block_match:
                mismatched_blocks.append(f"{block.name} (missing)")
            elif block_match.group(1).strip() != expected_block_content.strip():
                mismatched_blocks.append(block.name)

        # Add file-level additional_content to expected content (matches write_block_docs)
        file_additional = extract_manual_content(existing_content).get(
            "additional_content", ""
        )
        if file_additional:
            content_parts.append("<!-- MANUAL: additional_content -->")
            content_parts.append(file_additional)
            content_parts.append("<!-- END MANUAL -->")
            content_parts.append("")

        expected_content = file_header + "\n" + "\n".join(content_parts)

        if existing_content.strip() != expected_content.strip():
            print(f"OUT OF SYNC: {file_path}")
            if mismatched_blocks:
                print(f"  Affected blocks: {', '.join(mismatched_blocks)}")
            out_of_sync_details.append((file_path, mismatched_blocks))
            all_match = False

    # Check overview at the parent directory (docs/integrations/)
    root_dir = output_dir.parent
    block_dir_name = output_dir.name  # "block-integrations"
    block_dir_prefix = f"{block_dir_name}/"

    overview_path = root_dir / "README.md"
    if overview_path.exists():
        existing_overview = overview_path.read_text(encoding="utf-8")
        expected_overview = generate_overview_table(blocks, block_dir_prefix)
        if existing_overview.strip() != expected_overview.strip():
            print("OUT OF SYNC: README.md (overview)")
            print("  The blocks overview table needs regeneration")
            out_of_sync_details.append(("README.md", ["overview table"]))
            all_match = False
    else:
        print("MISSING: README.md (overview)")
        out_of_sync_details.append(("README.md", ["overview table"]))
        all_match = False

    # Check SUMMARY.md at the parent directory
    summary_path = root_dir / "SUMMARY.md"
    if summary_path.exists():
        existing_summary = summary_path.read_text(encoding="utf-8")
        expected_summary = generate_summary_md(blocks, root_dir, block_dir_prefix)
        if existing_summary.strip() != expected_summary.strip():
            print("OUT OF SYNC: SUMMARY.md (navigation)")
            print("  The GitBook navigation needs regeneration")
            out_of_sync_details.append(("SUMMARY.md", ["navigation"]))
            all_match = False
    else:
        print("MISSING: SUMMARY.md (navigation)")
        out_of_sync_details.append(("SUMMARY.md", ["navigation"]))
        all_match = False

    # Unfilled sections fail the check: the state left behind by a wipe is otherwise
    # indistinguishable from "in sync", which is how one passed CI.
    files_with_unfilled = []
    for file_path in file_mapping.keys():
        full_path = output_dir / file_path
        if full_path.exists():
            content = full_path.read_text(encoding="utf-8")
            unfilled_count = sum(1 for p in PLACEHOLDER_TEXTS if p in content)
            if unfilled_count > 0:
                files_with_unfilled.append((file_path, unfilled_count))

    if files_with_unfilled:
        print("\nUNFILLED: files with placeholder manual sections:")
        for file_path, count in sorted(files_with_unfilled):
            print(f"  {file_path}: {count} unfilled section(s)")
        print(
            f"\nTotal: {len(files_with_unfilled)} files with unfilled manual sections"
        )
        all_match = False

    if orphans:
        print("\n" + format_orphan_report(orphans))
        all_match = False

    return all_match


def main():
    parser = argparse.ArgumentParser(
        description="Generate block documentation from code introspection"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for generated docs",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check if docs are in sync (for CI), exit 1 if not",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose output",
    )
    parser.add_argument(
        "--rekey",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="Carry manual prose from an old block heading over to its new name "
        "(repeatable)",
    )
    parser.add_argument(
        "--allow-orphaned-manual",
        action="store_true",
        help="Overwrite manual prose that no block claims, e.g. after a real deletion",
    )

    args = parser.parse_args()

    try:
        rename_map = parse_rekey_args(args.rekey)
    except ValueError as e:
        parser.error(str(e))

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    print("Loading blocks...")
    blocks = load_all_blocks_for_docs()
    print(f"Found {len(blocks)} blocks")

    if args.check:
        print(f"Checking docs in {args.output_dir}...")
        in_sync = check_docs_in_sync(args.output_dir, blocks, rename_map)
        if in_sync:
            print("All documentation is in sync!")
            sys.exit(0)
        else:
            print("\n" + "=" * 60)
            print("Documentation is out of sync!")
            print("=" * 60)
            print("\nTo fix this, run one of the following:")
            print("\n  Option 1 - Run locally:")
            print(
                "    cd autogpt_platform/backend && poetry run python scripts/generate_block_docs.py"
            )
            print("\n  Option 2 - Ask Claude Code to run it:")
            print('    "Run the block docs generator script to sync documentation"')
            print("\n" + "=" * 60)
            sys.exit(1)
    else:
        print(f"Generating docs to {args.output_dir}...")
        try:
            write_block_docs(
                args.output_dir,
                blocks,
                verbose=args.verbose,
                rename_map=rename_map,
                allow_orphaned_manual=args.allow_orphaned_manual,
            )
        except OrphanedManualContentError as e:
            print("\n" + str(e), file=sys.stderr)
            sys.exit(1)
        print("Done!")


def parse_rekey_args(rekey_args: list[str]) -> dict[str, str]:
    """Parse repeated --rekey "OLD=NEW" arguments into {old heading: new heading}."""
    rename_map = {}
    for arg in rekey_args:
        old, sep, new = arg.partition("=")
        if not sep or not old.strip() or not new.strip():
            raise ValueError(f"--rekey expects OLD=NEW, got {arg!r}")
        rename_map[old.strip()] = new.strip()
    return rename_map


def find_block_manual_content(
    existing_content: str,
    block_name: str,
    rename_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Manual sections written under this block's heading, or under a --rekey'd old one."""
    headings = [block_name] + [
        old for old, new in (rename_map or {}).items() if new == block_name
    ]
    for heading in headings:
        pattern = rf"(?:^|\n)## {re.escape(heading)}\s*\n(.*?)(?=\n---|\Z)"
        match = re.search(pattern, existing_content, re.DOTALL)
        if match:
            return extract_manual_content(match.group(1))
    return {}


def collect_orphaned_manual_sections(
    output_dir: Path,
    file_mapping: dict[str, list[BlockDoc]],
    rename_map: dict[str, str] | None = None,
) -> dict[str, list[tuple[str, list[str]]]]:
    """Orphaned manual sections across every file the generator is about to rewrite."""
    orphans = {}
    for file_path, file_blocks in file_mapping.items():
        full_path = output_dir / file_path
        if not full_path.exists():
            continue
        file_orphans = find_orphaned_manual_sections(
            full_path.read_text(encoding="utf-8"),
            [b.name for b in file_blocks],
            rename_map,
        )
        if file_orphans:
            orphans[str(file_path)] = file_orphans
    return orphans


def find_orphaned_manual_sections(
    existing_content: str,
    block_names: Iterable[str],
    rename_map: dict[str, str] | None = None,
) -> list[tuple[str, list[str]]]:
    """
    Hand-written prose under headings that no current block claims.

    A block rename changes its generated heading, so the prose written under the old
    one would otherwise be replaced by a placeholder without anyone being told.
    Returns [(heading, [manual keys])].
    """
    rename_map = rename_map or {}
    claimed = set(block_names)
    orphans: list[tuple[str, list[str]]] = []

    for match in re.finditer(
        r"(?:^|\n)## ([^\n]+?)[ \t]*\n(.*?)(?=\n## |\Z)", existing_content, re.DOTALL
    ):
        heading = match.group(1)
        if heading in claimed or rename_map.get(heading) in claimed:
            continue
        written = sorted(
            key
            for key, content in extract_manual_content(match.group(2)).items()
            if key not in FILE_LEVEL_MANUAL_KEYS
            and content
            and content not in PLACEHOLDER_TEXTS
        )
        if written:
            orphans.append((heading, written))

    return orphans


class OrphanedManualContentError(Exception):
    """Manual prose exists under a heading no block claims; regenerating would drop it."""

    def __init__(self, orphans: dict[str, list[tuple[str, list[str]]]]):
        self.orphans = orphans
        super().__init__(format_orphan_report(orphans))


def format_orphan_report(orphans: dict[str, list[tuple[str, list[str]]]]) -> str:
    lines = [
        "Refusing to write: hand-written documentation would be lost.",
        "",
        "These headings carry manual content but match no current block —",
        "most likely a block was renamed and the docs still use its old name:",
        "",
    ]
    for file_path, file_orphans in sorted(orphans.items()):
        lines.append(f"  {file_path}")
        for heading, keys in file_orphans:
            lines.append(f"    ## {heading}  ({', '.join(keys)})")
    lines += [
        "",
        "Carry the prose over to the new name:",
        "",
        '    poetry run python scripts/generate_block_docs.py --rekey "OLD NAME=NEW NAME"',
        "",
        "Or, if the block really was deleted and the prose should go with it:",
        "",
        "    poetry run python scripts/generate_block_docs.py --allow-orphaned-manual",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
