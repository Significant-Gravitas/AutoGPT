"""The Default voices ElevenLabs switches off on 2026-12-31, and the replacement
it suggests for each (elevenlabs.io/docs/help-center/product/voices/my-voices/
what-are-default-voices, read 2026-12-11). Its API lists two more, Adam and
Bella, which that page doesn't name. For Callum the page gives
fs2OqxduwXgp9foh2xjK, which ElevenLabs answers with voice_not_found; the
Voice Library's "Callum - Husky Trickster" is 5OSluWlAJntR1KG2pWaB."""

from datetime import date, datetime, timezone

# "All our Default voices will expire on December 31, 2026". Until that day a
# voice is sent as chosen: the replacements are Voice Library voices, which
# ElevenLabs refuses a free-plan key, and they sound a little different.
DEFAULT_VOICES_EXPIRE_ON = date(2026, 12, 31)

_REPLACEMENT_VOICES: dict[str, str] = {
    "CwhRBWXzGAHq8TQ4Fs17": "gOupLcAkjEnguROwi4oS",  # Roger -> Darian
    "EXAVITQu4vr4xnSDxMaL": "OZ0L6eISlOejga3XjDFt",  # Sarah -> Talia
    "FGY2WhTYpPnrIDTdsKH5": "WQP7cQUF5aAS6Axh5yaa",  # Laura -> Elara
    "IKne3meq5aSn9XLyUdCD": "jSuBIjxMKhqIfb0wCK1F",  # Charlie -> Baxter
    "JBFqnCBsd6RMkjVDRZzb": "6WwXjDDEMyNmFG95zycZ",  # George -> Eldrin
    "N2lVS1w4EtoT3dr4eOWO": "5OSluWlAJntR1KG2pWaB",  # Callum -> Callum (library)
    "SAz9YHcvj6GT2YYXdXww": "dvbL7qkNGZY1IqPGZAjM",  # River -> Elowen
    "SOYHLrjzK2X1ezoPC6cr": "10NkTYmU7tSz3Kkl3Lex",  # Harry -> Kaelen
    "TX3LPaxmHKxFdv7VOQHJ": "ktkP7Nsj67dw2zcplQYt",  # Liam -> Lawrence
    "Xb7hH8MSUJpSbSDYk0k2": "BFd5oBc2DDna33pSi4Gf",  # Alice -> Alicia
    "XrExE9yKIg1WjnnlVkGX": "QtY3JBOUKEB5xzrRfOKc",  # Matilda -> Maisie
    "bIHbv24MWmeRgasZH58o": "7QN34D2r3hCNwbOYIeK0",  # Will -> Warren
    "cgSgspJ2msm6clMCkdW9": "g7LVvkPWALzPxOQbF6OE",  # Jessica -> Jade
    "cjVigY5qzO86Huf0OWal": "l7kNoIfnJKPg7779LI2t",  # Eric -> Eddie
    "iP95p4xoKVk53GoZ742B": "AaOhDHYJ1XLZk74lXhdE",  # Chris -> Caleb
    "nPczCjzI2devNBz1zQrb": "8dEUmyPMdDdK91vboYih",  # Brian -> Sawyer
    "onwK4e9ZLuTAKqWW03F9": "fnYMz3F5gMEDGMWcH1ex",  # Daniel -> Finley
    "pFZP5JQG7iQjIQuC4Bku": "22N9cF8z0o7y23njdyaY",  # Lily -> Florence
    "pqHfZKP75CvOlQylNhV4": "FrS6cKLB1wg4WYgPa9GW",  # Bill -> Wyatt
}


def serving_voice_id(voice_id: str) -> str:
    """The voice ElevenLabs is asked for in place of *voice_id*: from the day
    the Default voices expire, the replacement of one of them. Any other id,
    an older Legacy voice ElevenLabs reroutes itself included, is unchanged."""
    if _today() < DEFAULT_VOICES_EXPIRE_ON:
        return voice_id
    return _REPLACEMENT_VOICES.get(voice_id, voice_id)


def _today() -> date:
    return datetime.now(timezone.utc).date()
