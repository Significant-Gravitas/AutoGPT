"""
Time zone name validation and serialization.

This file is adapted from pydantic-extra-types:
https://github.com/pydantic/pydantic-extra-types/blob/main/pydantic_extra_types/timezone_name.py

The MIT License (MIT)

Copyright (c) 2023 Samuel Colvin and other contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Modifications:
- Modified to always use pytz for timezone data to ensure consistency across environments
- Removed zoneinfo support to prevent environment-specific timezone lists
"""

from __future__ import annotations

import functools
import importlib.resources
from typing import Any, Callable

import pytz
from pydantic import GetCoreSchemaHandler, GetJsonSchemaHandler
from pydantic_core import PydanticCustomError, core_schema

# Cache the timezones at module level to avoid repeated computation
ALL_TIMEZONES: set[str] = set(pytz.all_timezones)

_FALLBACK_TIMEZONE_LINKS: dict[str, str] = {
    "America/Buenos_Aires": "America/Argentina/Buenos_Aires",
    "Asia/Calcutta": "Asia/Kolkata",
    "Asia/Katmandu": "Asia/Kathmandu",
    "Asia/Rangoon": "Asia/Yangon",
    "Asia/Saigon": "Asia/Ho_Chi_Minh",
    "Europe/Kiev": "Europe/Kyiv",
    "US/Central": "America/Chicago",
    "US/Eastern": "America/New_York",
    "US/Mountain": "America/Denver",
    "US/Pacific": "America/Los_Angeles",
}

# Names whose tzdata link points across a border; keep them intact so
# audience enrichment preserves country identification.
_CROSS_BORDER_ALIASES: frozenset[str] = frozenset(
    {
        "Africa/Asmera",
        "Africa/Timbuktu",
        "America/Coral_Harbour",
        "America/Virgin",
        "Antarctica/South_Pole",
        "Atlantic/Jan_Mayen",
        "Iceland",
        "Pacific/Johnston",
        "Pacific/Ponape",
        "Pacific/Truk",
        "Pacific/Yap",
    }
)


@functools.cache
def _load_country_zones() -> frozenset[str]:
    """Return zone names listed in tzdata's zone.tab for country lookup."""
    try:
        zone_tab = (
            importlib.resources.files("tzdata")
            .joinpath("zoneinfo")
            .joinpath("zone.tab")
            .read_text(encoding="utf-8")
        )
    except (FileNotFoundError, ImportError, ModuleNotFoundError, OSError):
        return frozenset()
    zones: set[str] = set()
    for line in zone_tab.splitlines():
        if line and not line.startswith("#"):
            parts = line.split("\t")
            if len(parts) >= 3:
                zones.add(parts[2])
    return frozenset(zones)


@functools.cache
def _load_timezone_links() -> dict[str, str]:
    """Return a mapping of legacy/alias IANA names to their canonical target zone."""
    links: dict[str, str] = dict(_FALLBACK_TIMEZONE_LINKS)
    try:
        tzdata_zi = (
            importlib.resources.files("tzdata")
            .joinpath("zoneinfo")
            .joinpath("tzdata.zi")
            .read_text(encoding="utf-8")
        )
    except (FileNotFoundError, ImportError, ModuleNotFoundError, OSError):
        return links
    for line in tzdata_zi.splitlines():
        if line.startswith("L "):
            parts = line.split()
            if len(parts) >= 3:
                links[parts[2]] = parts[1]
    return links


def canonicalize_timezone_name(name: str) -> str:
    """Resolve legacy IANA aliases to their canonical timezone identifier."""
    if (
        name in {"UTC", "GMT"}
        or name in _CROSS_BORDER_ALIASES
        or name in _load_country_zones()
    ):
        return name
    links = _load_timezone_links()
    current = name
    seen: set[str] = set()
    while current in links and current not in seen:
        seen.add(current)
        current = links[current]
    if current != name and current in ALL_TIMEZONES:
        return current
    return name


def get_timezones() -> set[str]:
    """Get timezones from pytz for consistency across all environments."""
    # Return cached timezone set
    return ALL_TIMEZONES


def timezone_name_settings(
    **kwargs: Any,
) -> Callable[[type[TimeZoneName]], type[TimeZoneName]]:
    def wrapper(cls: type[TimeZoneName]) -> type[TimeZoneName]:
        cls.strict = kwargs.get("strict", True)
        return cls

    return wrapper


@timezone_name_settings(strict=True)
class TimeZoneName(str):
    """TimeZoneName is a custom string subclass for validating and serializing timezone names."""

    __slots__: list[str] = []
    allowed_values: set[str] = set(get_timezones())
    allowed_values_list: list[str] = sorted(allowed_values)
    allowed_values_upper_to_correct: dict[str, str] = {
        val.upper(): val for val in allowed_values
    }
    strict: bool

    @classmethod
    def _validate(
        cls, __input_value: str, _: core_schema.ValidationInfo
    ) -> TimeZoneName:
        if __input_value not in cls.allowed_values:
            if not cls.strict:
                upper_value = __input_value.strip().upper()
                if upper_value in cls.allowed_values_upper_to_correct:
                    return cls(cls.allowed_values_upper_to_correct[upper_value])
            raise PydanticCustomError("TimeZoneName", "Invalid timezone name.")
        return cls(__input_value)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, _: type[Any], __: GetCoreSchemaHandler
    ) -> core_schema.AfterValidatorFunctionSchema:
        return core_schema.with_info_after_validator_function(
            cls._validate,
            core_schema.str_schema(min_length=1),
        )

    @classmethod
    def __get_pydantic_json_schema__(
        cls, schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
    ) -> dict[str, Any]:
        json_schema = handler(schema)
        json_schema.update({"enum": cls.allowed_values_list})
        return json_schema
