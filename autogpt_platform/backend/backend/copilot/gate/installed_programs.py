"""Where installers put programs on a person's own computer, by the path that a command names.

One that is there is what the person installed, as is one that a command names with no path
at all. In any other folder outside the chat's a program can be anyone's, and nobody looked
at it.
"""

import re

_HOME = r"(?:~|\$\{?HOME\}?|/Users/(?!Shared/)[^/\s\"']+|/home/[^/\s\"']+|/root)"
_NAME = r"(?!\.\.)[^/\s\"';&|()]+"
FOLDER = (
    rf"(?:/usr(?:/local(?:/go)?)?|/opt/local|/snap|/nix/store/{_NAME}|(?:/usr/local"
    rf"|/opt/homebrew|/home/linuxbrew/\.linuxbrew)(?:/(?:opt|Cellar)/{_NAME}(?:/{_NAME})?)?"
    rf"|{_HOME}/(?:go|\.(?:local|cargo|bun|deno|volta|poetry|npm-global|yarn|krew|pyenv|rbenv"
    r"|asdf)|\.(?:nvm/versions/node|(?:py|rb)env/versions|rustup/toolchains|virtualenvs"
    rf"|venvs)/{_NAME}|\.?(?:mini|ana)(?:conda|forge)3?(?:/envs/{_NAME})?))?"
    r"/(?:s?bin|shims|libexec)"
)


def _program(any_sign: str) -> str:
    """``any_sign``: of those that a name can have. A space only in quotes and before a
    word, else it would take what the program is given with it."""
    name = rf"(?!\.\.){any_sign}+"
    # So many folders deep: with no end to it, one long line would hold up everything else
    # for seconds.
    of_a_mac = (
        rf"/(?:(?:System|Library)/(?:Frameworks|Developer|Java|PrivateFrameworks)"
        rf"/(?:{name}/){{0,7}}(?:bin|libexec|MacOS)|(?:System/)?Applications/(?:{name}/){{0,2}}"
        rf"{name}\.app/Contents/(?:{name}/){{0,5}}(?:MacOS|bin|Resources))/{name}"
    )
    on_windows = (
        r"(?:(?:[A-Za-z]:|%SystemDrive%)\\(?:Program Files(?: \(x86\))?|Windows(?!\\(?i:Temp)\\)"
        rf"|Python\d+|ProgramData\\chocolatey|Users\\(?!(?i:Public)\\){name}\\(?:scoop"
        r"|AppData\\Local\\(?:Programs|Microsoft\\WindowsApps)))"
        r"|%(?:ProgramFiles(?:\(x86\))?|SystemRoot|windir)%(?!\\(?i:Temp)\\)"
        r"|%LOCALAPPDATA%\\(?:Programs|Microsoft\\WindowsApps))"
        rf"(?:\\{name}){{0,7}}\\{name}\.(?:exe|cmd|bat|com)"
    )
    return rf"(?:{FOLDER}/{name}|{of_a_mac}|{on_windows})"


PROGRAM = _program(r"[^\s/\\\"';&|()<>:]")
IN_QUOTES = _program(r"(?:[^\s/\\\"';&|<>:]| (?=[\w(]))")
_IN_QUOTES = re.compile(IN_QUOTES)


def is_installed(path: str) -> bool:
    return _IN_QUOTES.fullmatch(path) is not None
