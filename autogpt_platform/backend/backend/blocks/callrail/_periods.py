"""Which days a list or a summary covers.

https://apidocs.callrail.com/#filtering-data-by-date
https://apidocs.callrail.com/#time-zones
"""

from datetime import date
from typing import Literal

from backend.sdk import SchemaField

from ._accounts import AccountInput
from ._api import Params

Period = Literal[
    "recent",
    "today",
    "yesterday",
    "last_7_days",
    "last_30_days",
    "this_month",
    "last_month",
    "this_year",
    "last_year",
]


class PeriodInput(AccountInput):
    period: Period = SchemaField(
        default="recent",
        description=(
            "Days to cover. recent is the past week with today; last_7_days and "
            "last_30_days leave today out. Not used when start_date is given"
        ),
        advanced=False,
    )
    start_date: date | None = SchemaField(
        default=None,
        description=(
            "First day to include, instead of a period. CallRail keeps calls and "
            "forms for 25 months"
        ),
    )
    end_date: date | None = SchemaField(
        default=None,
        description="Last day to include, all of it. Empty means up to now",
    )
    time_zone: str = SchemaField(
        default="",
        description=(
            "Time zone the days are in, e.g. America/Chicago. Empty uses the one "
            "set in CallRail for the person who made the API key"
        ),
        advanced=True,
    )

    def period_params(self) -> Params:
        zone = self.time_zone.strip()
        if zone and zone not in _TIME_ZONES:
            raise ValueError(
                f"CallRail has no time zone {zone!r}. Use the name of a bigger city "
                "with the same time, such as America/New_York for Toronto, or leave "
                "it empty for the one set in CallRail."
            )
        return self._days() + ([("time_zone", zone)] if zone else [])

    def _days(self) -> Params:
        if self.start_date is None:
            if self.end_date:
                raise ValueError("Give a start_date as well as the end_date.")
            return [("date_range", self.period)]
        days = [("start_date", self.start_date.isoformat())]
        if self.end_date:
            if self.end_date < self.start_date:
                raise ValueError("The end date is before the start date.")
            days.append(("end_date", self.end_date.isoformat()))
        return days


# The names CallRail lists. It does not say what it does with any other, and
# days in the wrong time zone would look right.
_TIME_ZONES = frozenset(
    """
    Africa/Algiers Africa/Cairo Africa/Casablanca Africa/Harare Africa/Johannesburg
    Africa/Monrovia Africa/Nairobi America/Argentina/Buenos_Aires America/Bogota
    America/Caracas America/Chicago America/Chihuahua America/Denver America/Godthab
    America/Guatemala America/Guyana America/Halifax America/Indiana/Indianapolis
    America/Juneau America/La_Paz America/Lima America/Los_Angeles America/Mazatlan
    America/Mexico_City America/Monterrey America/Montevideo America/New_York
    America/Phoenix America/Regina America/Santiago America/Sao_Paulo
    America/St_Johns America/Tijuana Asia/Almaty Asia/Baghdad Asia/Baku Asia/Bangkok
    Asia/Chongqing Asia/Colombo Asia/Dhaka Asia/Hong_Kong Asia/Irkutsk Asia/Jakarta
    Asia/Jerusalem Asia/Kabul Asia/Kamchatka Asia/Karachi Asia/Kathmandu
    Asia/Kolkata Asia/Krasnoyarsk Asia/Kuala_Lumpur Asia/Kuwait Asia/Magadan
    Asia/Muscat Asia/Novosibirsk Asia/Rangoon Asia/Riyadh Asia/Seoul Asia/Shanghai
    Asia/Singapore Asia/Srednekolymsk Asia/Taipei Asia/Tashkent Asia/Tbilisi
    Asia/Tehran Asia/Tokyo Asia/Ulaanbaatar Asia/Urumqi Asia/Vladivostok
    Asia/Yakutsk Asia/Yekaterinburg Asia/Yerevan Atlantic/Azores Atlantic/Cape_Verde
    Atlantic/South_Georgia Australia/Adelaide Australia/Brisbane Australia/Darwin
    Australia/Hobart Australia/Melbourne Australia/Perth Australia/Sydney Etc/UTC
    Europe/Amsterdam Europe/Athens Europe/Belgrade Europe/Berlin Europe/Bratislava
    Europe/Brussels Europe/Bucharest Europe/Budapest Europe/Copenhagen Europe/Dublin
    Europe/Helsinki Europe/Istanbul Europe/Kaliningrad Europe/Kiev Europe/Lisbon
    Europe/Ljubljana Europe/London Europe/Madrid Europe/Minsk Europe/Moscow
    Europe/Paris Europe/Prague Europe/Riga Europe/Rome Europe/Samara Europe/Sarajevo
    Europe/Skopje Europe/Sofia Europe/Stockholm Europe/Tallinn Europe/Vienna
    Europe/Vilnius Europe/Volgograd Europe/Warsaw Europe/Zagreb Pacific/Apia
    Pacific/Auckland Pacific/Chatham Pacific/Fakaofo Pacific/Fiji
    Pacific/Guadalcanal Pacific/Guam Pacific/Honolulu Pacific/Majuro Pacific/Midway
    Pacific/Noumea Pacific/Pago_Pago Pacific/Port_Moresby Pacific/Tongatapu
    """.split()
)
