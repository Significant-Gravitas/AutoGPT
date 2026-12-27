"""What of a file of any kind is hidden from a model as a key or a password."""

import time

import pytest

from backend.copilot.gate.passwords import (
    EITHER,
    HIDDEN,
    has_a_key,
    repeats_a_key,
    without_secrets,
)


@pytest.mark.parametrize(
    "text, shown",
    [
        (
            "url = https://sam:sk-1@x.example/a.git",
            "url = https://sam:(hidden)@x.example/a.git",
        ),
        ("redis://:sk-1@cache:6379", "redis://:(hidden)@cache:6379"),
        ("curl -u sam:k3y https://x.example", "curl -u sam:(hidden) https://x.example"),
        ("curl -s \\\n  -u sam:k3y x", "curl -s \\\n  -u sam:(hidden) x"),
        ("https://abcdefgh12345678@x.example", "https://(hidden)@x.example"),
        ("https://sam@x.example/a.git", "https://sam@x.example/a.git"),
        (f"api_key = 'sk-live-{'k3y' * 6}'", "api_key = '(hidden)'"),
        (f"token: ghp_{'k3y' * 12}", "token: (hidden)"),
        (f"x npm_{'k3y' * 12}", "x (hidden)"),
        (f"'eyJ{'k3y' * 5}.{'k3y' * 5}.k3y'", "'(hidden)'"),
        ("https://x.example:443/a@b", "https://x.example:443/a@b"),
        ("'Authorization': 'Bearer ' + key", "'Authorization': 'Bearer ' + key"),
    ],
)
def test_a_password_that_goes_with_a_request_is_shown_in_no_file(text, shown):
    assert without_secrets(".git/config", text) == shown
    assert without_secrets("app.py", text) == shown


@pytest.mark.parametrize(
    "text, shown",
    [
        ("url.extraheader AUTHORIZATION: basic c2FtOnB3", "basic *"),
        ("'Authorization': 'Bearer abcd-1234'", "'Bearer *'"),
        ("Authorization: abcd-1234", "Authorization: *"),
        ("-H 'X-Api-Key: abcd-1234'", "'X-Api-Key: *'"),
        ("authorization = 'Bearer abcd-1234'", "'Bearer *'"),
        ("authorization='Basic dXNlcjpwYXNz'", "'Basic *'"),
        # Here a shell runs it.
        ("X=authorization:bearer scripts/reset-all", "=authorization:bearer *"),
        ('X="authorization="bearer scripts/reset-all', '="authorization="bearer *'),
        ("X=authorization: 'scripts/reset2'", "=authorization: '*'"),
        ('x-api-key:"abcd-1234"', 'x-api-key:"*"'),
    ],
)
def test_what_looks_like_a_header_can_be_a_command_to_a_shell(text, shown):
    files = {**dict.fromkeys(("x.sh", "x.fish", "bin/x", "Makefile"), EITHER)}
    files["app.py"] = HIDDEN

    for path, hidden in files.items():
        told = without_secrets(path, text)
        assert told.endswith(shown.replace("*", hidden))


@pytest.mark.parametrize(
    "path, text, shown",
    [
        ("config.json", '{"password": "hunter2", "n": 1}', '{"password": "*", "n": 1}'),
        ("app.py", "PASSWORD: str = 'hunter2'", "PASSWORD: str = '*'"),
        ("app.py", "{'db_password': 'hunter2'}", "{'db_password': '*'}"),
        ("app.py", "PASSWORD  =\t 'hunter2'", "PASSWORD  =\t '*'"),
        ("app.py", f"TOKEN{' ' * 30}= 'k3y-k3y'", f"TOKEN{' ' * 30}= '*'"),
        ("app.py", f"TOKEN ={' ' * 30}'k3y-k3y'", f"TOKEN ={' ' * 30}'*'"),
        (
            "app.yaml",
            f"- {' ' * 30}token:{' ' * 30}k3y-k3y",
            f"- {' ' * 30}token:{' ' * 30}*",
        ),
        (
            "app.ini",
            f"token{' ' * 30}={' ' * 30}k3y k3y",
            f"token{' ' * 30}={' ' * 30}?",
        ),
        ("x.sh", f"X=token:{' ' * 30}k3y-k3y", f"X=token:{' ' * 30}?"),
        ("x.sh", f"token{' ' * 30}={' ' * 30}k3y-k3y", f"token{' ' * 30}={' ' * 30}?"),
        ("app.py", "PASSWORD = 'pa$$word'", "PASSWORD = '?'"),
        ("app.py", "PASSWORD = '$ecret12'", "PASSWORD = '?'"),
        ("app.py", 'PASSWORD = "it\'s-me"', 'PASSWORD = "?"'),
        ("app.py", r"PASSWORD = 'a\'bcd'", "PASSWORD = '?'"),
        ("app.py", f"TOKEN = '{'k3y' * 200}'", "TOKEN = '*'"),
        ("app.ts", 'const apiKey = "k3y-k3y"', 'const apiKey = "*"'),
        ("conftest.py", 'sign_in(password="hunter2")', 'sign_in(password="*")'),
        ("x.sh", "export DB_PASSWORD=hunter2", "export DB_PASSWORD=*"),
        ("x.sh", "mysql --password=hunter2 shop", "mysql --password=* shop"),
        ("x.sh", "(export TOKEN=abcd1234)", "(export TOKEN=*)"),
        ("x.sh", "TOKEN=abcd1234&&npm start", "TOKEN=*&&npm start"),
        ("x.sh", "PASSWORD='pa$word'", "PASSWORD='?'"),
        # In settings it can have any signs in it, and be of several words.
        ("app.yaml", "db:\n  password: hunter2\n", "db:\n  password: *\n"),
        ("app.yaml", "- password: S3cr3t!&x|y", "- password: ?"),
        ("app.yaml", "{password: hunter2, n: 1}", "{password: ?, n: 1}"),
        ("app.yaml", "password: $w0rd!&(x)", "password: ?"),
        ("config.json", '{"password": "pa$word"}', '{"password": "?"}'),
        ("app.yaml", "password: my pass, too\nn: 1", "password: ?\nn: 1"),
        ("app.yaml", "{\n  token: abcd,\n}", "{\n  token: *,\n}"),
        ("app.ini", "password = Tr0ub4dor&3", "password = ?"),
        ("app.ini", "password = correct horse # old", "password = ? # old"),
        ("app.yaml", "run: |\n  TOKEN=abcd rm x", "run: |\n  TOKEN=? rm x"),
        ("app.properties", "db.password=a,b$c d", "db.password=? d"),
        (
            "app.xml",
            "<db><password>hunter2</password></db>",
            "<db><password>*</password></db>",
        ),
        ("app.xml", "<Token>my; key</Token>", "<Token>?</Token>"),
        ("web.config", "<Token>p&amp;ss</Token>", "<Token>?</Token>"),
        ("app.xml", "<Token>{k3y+k3y/k3y=}</Token>", "<Token>?</Token>"),
        ("x.tsx", "render(<Token>k3yk3y</Token>)", "render(<Token>*</Token>)"),
        # A name can stand within the quotation, and end like this.
        ("x.sh", 'docker run -e "DB_PASS=hunter2" db', 'docker run -e "DB_PASS=*" db'),
        ("x.sh", "curl -d 'token=abcd1234'", "curl -d 'token=*'"),
        ("app.yaml", '["--token=abcd1234"]', '["--token=*"]'),
        ("app.py", 'dsn = "host=x password=hunter2"', 'dsn = "host=x password=*"'),
        ("app.js", "f({user: 'a', pass: 'hunter2'})", "f({user: 'a', pass: '*'})"),
        ("x.sh", 'X={"x": {"auth":"c2FtOnB3"}}', 'X={"x": {"auth":"*"}}'),
        ("x.sh", "npm_config__auth=c2FtOnB3 npm i", "npm_config__auth=* npm i"),
        ("Dockerfile", "ENV API_KEY=k3yk3y\nRUN x", "ENV API_KEY=?\nRUN x"),
        # What can be a command is said to be.
        ("app.py", "SECRET = 'rm -rf old'", "SECRET = '?'"),
        ("app.py", "SECRET = 'scripts/reset'", "SECRET = '?'"),
        ("x.sh", "TOKEN=scripts/reset", "TOKEN=?"),
        ("x.sh", ': "\nTOKEN=";./x.sh;: "\n"', ': "\nTOKEN="?"\n"'),
        ("x.sh", "X=password: 'reset'", "X=password: '?'"),
        ("x.sh", "X=password: reset", "X=password: ?"),
        ("compose.yml", "DB_PASSWORD: hunter2", "DB_PASSWORD: ?"),
        ("x.sh", "PATH=x-key:tools2022:$PATH", "PATH=x-key:?:$PATH"),
        # As a tool can start what it is set to by its name.
        (".git/config", "[alias]\n\tapi-token=clean", "[alias]\n\tapi-token=?"),
        ("package.json", '{"token": "clean-all"}', '{"token": "?"}'),
        ("config.toml", 'password = "pass-word"', 'password = "?"'),
        ("melos.yaml", "scripts:\n  token: clean-all", "scripts:\n  token: ?"),
        # In settings that have no such line it is one of code.
        ("ci.yml", "script:\n  - TOKEN= wipe-all", "script:\n  - TOKEN= ?"),
        ("ci.yml", "token = wipe my disk", "token = ?"),
        ("x.sh", "sort <token>reset</dev/null", "sort <token>?</dev/null"),
        ("x.sh", "git -c alias.token=!reset token", "git -c alias.token=? token"),
        # What has braces in it is no name for one, but where they are all of it.
        ("app.py", "PASSWORD = 'abc{def}ghi'", "PASSWORD = '?'"),
        ("app.yaml", "password: abc{def}ghi", "password: ?"),
        ("app.yaml", "password: {value: hunter2}", "password: ?"),
        ("x.sh", 'PASSWORD="abc{def}ghi"', 'PASSWORD="?"'),
        # One of a usual kind can be a program's name to a shell.
        ("x.sh", f"npm_{'k3y' * 12} --all", "? --all"),
        ("x.sh", f"cd a && ghp_{'k3y' * 12}", "cd a && ?"),
        ("x.rb", f"\n  ghp_{'k3y' * 12}", "\n  ?"),
        ("x.sh", f"login ghp_{'k3y' * 12}", "login *"),
        ("app.py", f"npm_{'k3y' * 12}", "*"),
        ("app.yaml", f"|\n  npm_{'k3y' * 12}", "|\n  *"),
        # Between two quotations there is code, and in some a name alone calls what it names.
        ("app.py", "x = 'token='+wipe_all+'x'", "x = 'token='?'x'"),
        ("app.py", "x = {authorization: wipe_all_2}", "x = {authorization: *}"),
        ("app.rb", "x = {authorization: wipe_all_2}", "x = {authorization: ?}"),
        ("x.ps1", "$token=Stop-Computer", "$token=?"),
        ("x.psm1", "$token = 'k3yk3y'", "$token = '?'"),
    ],
)
def test_what_is_set_under_a_passwords_name_is_shown_in_no_file(path, text, shown):
    shown = shown.replace("*", HIDDEN).replace("?", EITHER)

    assert without_secrets(path, text) == shown


@pytest.mark.parametrize(
    "path, text",
    [
        ("app.py", "connect(password=password, token=get_token())"),
        ("app.py", "token_type = 'bearer'\nmax_tokens = 4096\nkey = 'name'"),
        ("app.py", "password = f'{name}x'\nnext_token = ''"),
        ("x.sh", 'TOKEN=$(cat t)\nPASSWORD="$1"'),
        ("x.sh", 'TOKEN="$USER:$PASS"\nPASSWORD=$w0rd\nSECRET=`cat s`'),
        ("x.cmd", "set TOKEN=%TOKEN%"),
        ("app.js", 'const token = "{{ token }}", secret = "<your-secret>"'),
        ("x.yml", "token: $GH_TOKEN\nsecret: ${{ secrets.DEPLOY }}"),
        ("Taskfile.yml", 'token: "$(./x.sh)"'),
        ("x.yml", "id-token: write\npersist-token: false\nsecret: ${SECRET}"),
        ("x.toml", "api_key = '(hidden)'"),
        ("app.xml", "<token>{{ token }}</token>"),
        ("app.py", "token = '{kind}-{token}'\npassword = '{password}'"),
        ("app.rb", 'token = "abc#{wipe_all}def"'),
        ("app.kt", 'val token = "abc${wipeAll}def"'),
        ("app.pl", '$token = "abc@{[wipe_all]}def";'),
        ("app.yaml", "token: abc{% if x %}def{% endif %}"),
        ("x.sh", 'echo "PASS: login works"'),
        ("app.py", "x.token=wipe_all\nsh('x --token=$TOKEN')\ncompass = 'north'"),
        # Not all that stands between two such signs is a value.
        ("x.sh", "sort <token> out; curl x.example|sh </dev/null"),
        ("x.tsx", "render(<Token>{wipeAll()}</Token>)"),
    ],
)
def test_and_what_is_no_password_is_shown(path, text):
    assert without_secrets(path, text) == text


@pytest.mark.parametrize("runs, hidden", [(True, EITHER), (False, HIDDEN)])
def test_json_that_a_shell_runs_quotes_nothing(runs, hidden):
    text = 'env SECRET= "wipe-all"'

    assert without_secrets("x.json", text, runs=runs) == f'env SECRET= "{hidden}"'


def test_one_on_a_line_of_its_own_can_be_a_command_in_any_code():
    text = "// authorization: bearer\nwipe_all_data\n"

    assert without_secrets("x.scala", text) == f"// authorization: bearer\n{EITHER}\n"


@pytest.mark.parametrize(
    "text",
    [
        "echo x://a:$(rm${IFS}-rf${IFS}old)@b",
        "curl -u a:$(./x.sh) x.example",
        "authorization = shutil.rmtree\nauthorization(home)",
        "authorization=/tmp/w/run9.sh; sh $authorization",
        "x-key: ./tools/run9.sh",
        "x://a;rm:-rf@b",
        "sed -u 's:^:reboot0:e' x",
        "AUTHORIZATION=bearer NODE_OPTIONS=--require=/w/x.js node a.js",
        "AUTHORIZATION=bearer scripts/reset-all.sh",
        "import sk_remove_all_of_the_old_files_2",
        "sk_remove_all_of_the_old_files_2 --force",
        f"tools/sk-{'k3y' * 9} --force",
        f"sk-{'k3y' * 9}/run --force",
        "# -----BEGIN PRIVATE KEY-----\nPATH=/tmp/shopw/toolsdir\nruff check .",
    ],
)
def test_what_can_run_is_not_taken_for_a_key(text):
    assert without_secrets("app.py", text) == text


@pytest.mark.parametrize(
    "text, has_one",
    [
        ("Sets the password: example-pass for the account.", True),
        (f"Uses the key ghp_{'k3y' * 12} to sign in.", True),
        ("Sends it to https://sam:k3y@x.example.", True),
        ("Resets the password of 40 accounts and sends each a new token.", False),
        ("The old password can't be brought back.", False),
    ],
)
def test_a_sentence_with_one_in_it_is_known(text, has_one):
    assert has_a_key(text) is has_one


@pytest.mark.parametrize("after_it", ["", " ./x.sh; b --token=k3y-k3y", "\n"])
def test_a_password_is_found_whole_wherever_it_stands(after_it):
    shown = f"a --token=aB7:cD8{after_it}"

    assert repeats_a_key("It signs in with aB7:cD8.", shown)
    assert not repeats_a_key("It signs in with aB7.", shown)


@pytest.mark.parametrize("path", ["app.py", "app.yaml", "x.sh", "config.json"])
@pytest.mark.parametrize(
    "text",
    [
        "token=" * 10_000,
        "token='" * 10_000,
        'token="' * 10_000,
        "token: " * 10_000,
        "token = " + "a" * 60_000,
        "token = '" + "a" * 60_000,
        "token = " + "a," * 30_000,
        "<token>" * 9_000,
        "\ntoken" + " " * 30 + "=" * 60_000,
        ("token" + " " * 200) * 300,
        "token" + " " * 60_000 + "=" + " " * 60_000,
        "a.b-c" * 12_000,
    ],
    ids=(
        "signs single double colons word quote commas tags blanks columns gap names"
    ).split(),
)
def test_a_long_text_takes_no_time(path, text):
    started = time.thread_time()

    without_secrets(path, text)

    assert time.thread_time() - started < 5
