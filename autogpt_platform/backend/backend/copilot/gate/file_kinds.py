"""What a file on the person's own computer is for, and what names it, as far as its name
tells. One of no known kind counts as code: a program can have any ending, or none."""

import re
import unicodedata

# A tool that is started in a folder reads these there, or runs them, without being told
# to: tests, and settings, build files and hooks.
_TESTS = re.compile(
    r"(^|[/\\])(tests?\.py|test_[^/\\]+\.py|test[^/\\]*\.txt"
    r"|[^/\\]+[._](test|spec|cy|e2e)\.\w+|[^/\\]*(tests?|spec)\.(java|kt|cs|vb|scala|php))$",
    re.IGNORECASE,
)
_OF_TESTS = re.compile(r"(^|[/\\])(__tests__|tests?|specs?|t|e2e)[/\\]", re.IGNORECASE)
_SET_UP = re.compile(
    r"(^|[/\\])(conftest\.py|(site|user)customize\.py|[^/\\]+\.pth|setup\.py|noxfile\.py"
    r"|requirements[^/\\]*\.txt|(gnu)?makefile|cmakelists\.txt|dockerfile[^/\\]*|build\.rs"
    r"|(rake|just|gem|proc|task|gulp|grunt|vagrant|jenkins|pip|pod|cart|cap|guard|fast"
    r"|danger|tilt|earth|snake|brew)file(\.(?!lock$)[^/\\]*)?|sconstruct|sconscript"
    r"|workspace(\.bazel)?|build(\.bazel)?|(meson|module)\.(build|bazel)|go\.(mod|work)"
    r"|(docker-)?compose[^/\\]*\.ya?ml|build\.gradle(\.kts)?|(lefthook|mkdocs|serverless"
    r"|pnpm-workspace|action|environment|pubspec|buildspec|cloudbuild|skaffold|dvc|melos"
    r"|moon|package-scripts|process-compose)[^/\\]*\.ya?ml"
    r"|(package|composer|nodemon|nx|turbo|angular|lerna|biome|deno|devbox|vercel|firebase"
    r"|wrangler|cdk|project|workspace|rush|app|eas|nest-cli|import_?map|[jt]sconfig[^/\\]*)"
    r"\.jsonc?|(pom|build|phpunit)\.xml(\.dist)?|[^/\\]+\.conf(ig)?(\.\w+)?"
    r"|[^/\\]+\.(ini|toml|cfg|properties|mk|cmake|props|targets|\w+proj|nix|bzl|gypi?|sbt)"
    r"|\.git[/\\](config|hooks[/\\][^/\\]+(?<!\.sample))|\.husky[/\\][^/\\]+|\.envrc"
    # What a dot hides is settings, and so is what is in a folder that one does.
    r"|\.(?!env)[^/\\.]+(\.(json\w?|ya?ml|[cm]?[jt]s))?"
    r"|\.(?!git[/\\])[^/\\]+[/\\]([^/\\]+[/\\]){0,20}+[^/\\]+\.(json\w?|ya?ml|xml))$",
    re.IGNORECASE,
)
_SETTINGS = re.compile(
    r"(^|[/\\])([^/\\]*\.env([._-][^/\\]*)?(?<!\.json)(?<!\.yaml)(?<!\.yml)(?<!\.toml)"
    r"|\.envrc|\.dev\.vars|\.npmrc)$",
    re.IGNORECASE,
)
_SECRETS = re.compile(
    r"(^|[/\\])(id_[^/\\]+|[^/\\]*kubeconfig[^/\\]*|[^/\\]*(credential|secret)s?([._-][^/\\]*)?"
    r"|([^/\\]*[._-])?(auth|tokens?)\.(json|ya?ml|toml|ini|txt)"
    r"|[^/\\]*service[_-]?account[^/\\]*\.json|[^/\\]+\.tfstate([._-][^/\\]*)?"
    r"|[^/\\]+\.(pem|key|p8|p12|pfx|jks|keystore|ppk|kdbx|gpg|asc|tfvars))$",
    re.IGNORECASE,
)
# These hold nothing else, so none is shown for being settings as well.
_ONLY_SECRETS = re.compile(
    r"(^|[/\\])([._]netrc|\.pypirc|\.htpasswd|[^/\\]*pgpass[^/\\]*|\.vault-token|\.my\.cnf"
    r"|\.boto|\.s3cfg|\.docker[/\\]config\.json|\.kube[/\\]config|\.git-credentials"
    r"|[^/\\]*\.env[._-][^/\\]*)$",
    re.IGNORECASE,
)
# A tool can take its settings from any of these, and most that are named for secrets are
# that alone. But some say what is started.
_OF_SETTINGS = re.compile(
    r"\.(ini|toml|jsonc?|ya?ml|properties|conf|cfg|xml)$", re.IGNORECASE
)
_STARTS_THINGS = re.compile(
    r"(^|[/\\])((docker-)?compose([._-][^/\\]*)?|taskfile(\.[^/\\]*)?"
    r"|\.(github|gitea|forgejo)[/\\]workflows[/\\][^/\\]+)\.ya?ml$",
    re.IGNORECASE,
)
_CODE = re.compile(
    r"\.(py|pyi|ipynb|[mc]?[jt]s|[jt]sx|vue|svelte|sh|bash|zsh|fish|ps[md]?1|bat|cmd|vbs"
    r"|wsf|rb|pl|pm|php|go|rs|c|h|cc|cpp|hpp|java|kts?|swift|cs|lua|r|jl|exs?|scala"
    r"|groovy|gradle)$",
    re.IGNORECASE,
)
_SHELL = re.compile(r"\.(sh|bash|zsh|fish|ps1|bat|cmd)$", re.IGNORECASE)
# A program loads one of these as data, or as a page. Some of those run what is in a page.
_DATA = re.compile(
    r"\.(json\w?|geojson|ndjson|graphql|gql|proto|po|pot|strings|ics|vcf|eml|bib|tex"
    r"|md|markdown|rst|html?)$",
    re.IGNORECASE,
)
_NO_CODE = re.compile(
    r"\.(txt|rtf|csv|tsv|log|s?css|less|svg|png|jpe?g|gif|webp|bmp|tiff?|heic"
    r"|ico|icns|psd|pdf|epub|docx?|xlsx?|pptx?|od[pst]|pages|numbers|zip|gz|tgz|tar|7z|rar"
    r"|dmg|db|sqlite3?|parquet|feather|arrow|npy|npz|h5|map|woff2?|ttf|otf|mp[34]|m4a|mov"
    r"|avi|mkv|webm|wav|flac|ogg|srt|vtt|tmp|swp|bak|tsbuildinfo)$",
    re.IGNORECASE,
)
TEXTS = r"(?:txt|csv|tsv|log|tmp|bak|svg|s?css|less|srt|vtt|map|rtf)"
_TEXT = re.compile(rf"\.{TEXTS}$", re.IGNORECASE)
_NOTHING = re.compile(r"(^|[/\\])(\.DS_Store|\.gitkeep|Thumbs\.db|desktop\.ini)$", re.I)
# A tool makes these again and again: what it built, and what it installed. Not among them
# is what Python loads in the place of a source that is shown.
_MADE = re.compile(
    r"\.(o|a|obj|lib|dylib|dll|exe|class|jar|whl|lock)$|(^|[/\\])(package-lock\.json"
    r"|npm-shrinkwrap\.json|pnpm-lock\.yaml|go\.sum)$",
    re.IGNORECASE,
)
# `order-list`, `order_list` and `OrderList` can all name the same file.
_IN_A_WORD = re.compile(r"[_-]+")
_BETWEEN_WORDS = re.compile(r"\W+")
# What loads the folder that such a file is in says that folder's name.
_FOR_ITS_FOLDER = re.compile(r"^(__init__|__main__|index|mod)\.\w+$|\.(go|java|kt|cs)$")
# What a compiler adds to a name: ``helper.cpython-312-darwin.so``, ``Main$1.class``.
_BUILT_FOR = re.compile(r"(\.[^/\\]{0,80}\.(so|pyd|pyc)|\$[^/\\]{0,80}\.class)$")


def words(text: str) -> set[str]:
    plain = _IN_A_WORD.sub("", unicodedata.normalize("NFKC", text))
    return {word.casefold() for word in _BETWEEN_WORDS.split(plain) if word}


def is_named(path: str, said: set[str]) -> bool:
    """Whether ``said``, the words of a command or of code, name the file: by a path, or as
    a module is named. A name with no word in it always may be."""
    *folders, name = re.split(r"[/\\]", _BUILT_FOR.sub("", path))
    names = [name.rpartition(".")[0] or name]
    if folders and _FOR_ITS_FOLDER.search(name):
        names.append(folders[-1])
    return any(words(name) <= said for name in names)


def is_loaded_by_itself(path: str) -> bool:
    is_test = _TESTS.search(path) or (_OF_TESTS.search(path) and ends_as_code(path))
    return bool(is_test) or sets_up_a_tool(path)


def is_of_tests(folder: str) -> bool:
    """One where a test run looks by itself."""
    return _OF_TESTS.search(f"{folder}/") is not None


def sets_up_a_tool(path: str) -> bool:
    """One that changes what else a tool loads, or that a tool runs for all of a folder."""
    return _SET_UP.search(path) is not None


def ends_as_code(path: str) -> bool:
    return _CODE.search(path) is not None


def runs_in_a_shell(path: str) -> bool:
    """A script, or a file with commands in it as a build file has."""
    if ends_as_code(path):
        return _SHELL.search(path) is not None
    return sets_up_a_tool(path)


def is_data(path: str) -> bool:
    return _DATA.search(path) is not None or is_text(path)


def is_settings_file(path: str) -> bool:
    """One that a model is shown without its values, line by line."""
    return _SETTINGS.search(path) is not None and not ends_as_code(path)


def holds_secrets(path: str) -> bool:
    """No model is shown such a file. One whose name ends as code does, or that a tool runs
    by itself, is that, whatever else its name says."""
    if ends_as_code(path) or is_settings_file(path):
        return False
    if _ONLY_SECRETS.search(path):
        return True
    if not _SECRETS.search(path):
        return False
    if _OF_SETTINGS.search(path) and not _STARTS_THINGS.search(path):
        return True
    return not is_loaded_by_itself(path)


def holds_no_code(path: str) -> bool:
    """Plain text, tables and media, which no tool runs or takes its settings from."""
    if is_of_no_interest(path):
        return True
    return not is_loaded_by_itself(path) and _NO_CODE.search(path) is not None


def is_text(path: str) -> bool:
    """One of those that a tool runs, or takes a list from, only where it is told to."""
    return _TEXT.search(path) is not None and holds_no_code(path)


def is_of_no_interest(path: str) -> bool:
    """What a system keeps in a folder for itself."""
    return _NOTHING.search(path) is not None


def is_made_by_a_tool(path: str) -> bool:
    """One that is new after each build or install, and that something loads by name."""
    return _MADE.search(path) is not None
