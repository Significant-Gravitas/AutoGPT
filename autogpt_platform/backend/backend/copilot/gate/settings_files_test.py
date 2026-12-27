"""What a model is shown of a file with a person's keys."""

import time

import pytest

from backend.copilot.gate.settings_files import (
    for_a_model,
    for_its_places,
    without_values,
)

MORE = "(hidden, and more on this line)"
EITHER = "(hidden: a key, or a command)"


@pytest.mark.parametrize(
    "path, shown",
    [
        ("/shop/.env", "KEY=(hidden)"),
        (r"C:\shop\.env.local", "KEY=(hidden)"),
        (".env-prod", "KEY=(hidden)"),
        ("prod.env", "KEY=(hidden)"),
        (".envrc", "KEY=(hidden)"),
        ("/shop/.dev.vars", "KEY=(hidden)"),
        ("credentials", None),
        # Code by its name, and shown whole.
        ("shop.env.py", "KEY=1"),
        ("Makefile", "KEY=1"),
    ],
)
def test_which_files_are_shown_without_their_values(path, shown):
    assert for_a_model(path, b"KEY=1") == shown


@pytest.mark.parametrize(
    "text, shown",
    [
        ("SHOP_KEY=sk-1\nPORT=3000\n", "SHOP_KEY=(hidden)\nPORT=(hidden)"),
        ("export KEY='a b' # mine\r\nEMPTY=\n", "export KEY=(hidden)\nEMPTY="),
        ("# old key: sk-1\n\n  \nA=${HOME}/x", "A=(hidden)"),
        (
            'KEY="-----BEGIN A KEY-----\nMIIEv\n-----END A KEY-----"\nB=1',
            "KEY=(hidden)\nB=(hidden)",
        ),
        ("A='x\nrm -rf old'\r\n\r\nB=1", "A=(hidden)\nB=(hidden)"),
        ("export A=sk-1 B='sk 2'", "export A=(hidden) B=(hidden)"),
        ("\ufeffKEY=sk-1", "KEY=(hidden)"),
        ("A=1; B=2 && export C=3;", "A=(hidden); B=(hidden) && export C=(hidden)"),
        ("URL=http://x/?a=1&b=2", f"URL={MORE}"),
        ("A=$B/x:${C}", "A=(hidden)"),
        # A shell can work these out later on, and run what is in them.
        ("A='x[$(./x.sh)]'\nB=${PATH:A}", f"A={MORE}\nB={MORE}"),
        ("A=$'x[\\x24(./x.sh)]'", f"A={MORE}"),
        ("A='\\044(./x.sh)'\nB=${A@P}", f"A={MORE}\nB={MORE}"),
        ("A='x[`./x.sh`]'\nB=${!A}", f"A={MORE}\nB={MORE}"),
        # After a line with more than settings, a quotation can have started before one. Then
        # what is in it can be commands, but for a single word.
        (": '\nTOKEN='\nrm -rf old\n: '\n'", f": '\nTOKEN={MORE}\n'"),
        (': "\nTOKEN=";./x.sh;: "\nB=\'x\'\n"', f': "\nTOKEN={MORE}\nB=(hidden)\n"'),
        (
            "cat <<EOF\nTOKEN='$(./x.sh)'\nEOF\nB=1",
            f"cat <<EOF\nTOKEN={MORE}\nEOF\nB=(hidden)",
        ),
        (
            ": '\nKEY='-----BEGIN A KEY-----\nrun\n-----END A KEY-----'",
            f": '\nKEY={MORE}",
        ),
        (
            '"A=1\nKEY="-----BEGIN A KEY-----\n./x.sh\n-----END A KEY-----"\nX=1 #"',
            f'"A={MORE}\nKEY={MORE}\nX=(hidden)',
        ),
        ('A=1 "B=/../x"', f'A=(hidden) "B={MORE}'),
        ("A=1\nB=a(b\nC=2", f"A=(hidden)\nB={MORE}\nC=(hidden)"),
        ("1A=x/../x.sh", f"1A={MORE}"),
        ("MODE= ./x.sh", f"MODE= {MORE}"),
        ("KEY = sk-1", f"KEY = {MORE}"),
        ("KEY: sk-1", f"KEY: {MORE}"),
        ("my.key-1=sk-1", f"my.key-1={MORE}"),
        ('{\n  "KEY": "sk-1",\n  "B":"x"\n}', f'{{\n"KEY": {MORE}\n"B":{MORE}'),
        ('{"KEY": "sk-1", "B": "x"}', f'{{"KEY": {MORE} "B": {MORE}'),
        # What goes on after a value may be a part of it.
        ("KEY=two words", f"KEY={MORE}"),
        ("KEY = two words", f"KEY = {MORE}"),
        ("KEY=a;b", f"KEY={MORE}"),
        ("A=1 B=a|b", f"A=(hidden) B={MORE}"),
        ("A=sk-1 ./x.sh", f"A={MORE}"),
        ("KEY=sk-1\\\nrm -rf old", f"KEY={MORE}\nrm -rf old"),
        ('KEY="unfinished\nrm -rf old', f"KEY={MORE}\nrm -rf old"),
        # What sets nothing, or not only that, is a command.
        ("PORT=1\nrm -rf ~/Documents\n", "PORT=(hidden)\nrm -rf ~/Documents"),
        ("A=sk-1; rm -rf old", "A=(hidden); rm -rf old"),
        ("A=sk-1 | sh", "A=(hidden) | sh"),
        ("A=$(curl x.example)", "A=$(curl x.example)"),
        ('A="`./x.sh`"', 'A="`./x.sh`"'),
        ("dd if=/dev/zero of=/dev/disk2", "dd if=/dev/zero of=/dev/disk2"),
        ("true; API_KEY=sk-1 B=2 ./x.sh", "true; API_KEY=(hidden) B=2 ./x.sh"),
        ("[ -f .x ] && . ./.x", "[ -f .x ] && . ./.x"),
        # Where the shell ends a quotation that seems to go on.
        ("A=$'\\''\nrm -rf old\n#'", f"A={MORE}\nrm -rf old"),
        ('A="\\\\"\nrm -rf old\n#"', f"A={MORE}\nrm -rf old"),
        ("KEY: ; rm -rf old", "KEY: ; rm -rf old"),
        # So is what makes a program load something.
        ("NODE_OPTIONS=--require ./x.js", "NODE_OPTIONS=--require ./x.js"),
        ("export PATH=./key:./bin:$PATH", "export PATH=./key:./bin:$PATH"),
        ("GIT_SSH_COMMAND='ssh -i x'", "GIT_SSH_COMMAND='ssh -i x'"),
        ("GIT_ASKPASS=./x.sh", "GIT_ASKPASS=./x.sh"),
        ("NODE_PATH=./lib", "NODE_PATH=./lib"),
        ("npm_config_script_shell=./x.sh", "npm_config_script_shell=./x.sh"),
        ("LD_LIBRARY_PATH=./lib", "LD_LIBRARY_PATH=./lib"),
        (
            "registry=https://sam:k3y@x.example/",
            "registry=https://sam:(hidden)@x.example/",
        ),
        (
            "GIT_CONFIG_VALUE_0='AUTHORIZATION: basic c2FtOnB3'",
            f"GIT_CONFIG_VALUE_0='AUTHORIZATION: basic {EITHER}'",
        ),
        # What looks like a key can be a folder there, or a file.
        ("PATH=x-key:tools2/bin:$PATH", f"PATH=x-key:{EITHER}:$PATH"),
        ("PATH=x-key:tools2022:$PATH", f"PATH=x-key:{EITHER}:$PATH"),
        ("PATH=x://a:tools2@b:$PATH", f"PATH=x://a:{EITHER}@b:$PATH"),
        (
            "NODE_OPTIONS=--require x-key:tools2/x.js",
            f"NODE_OPTIONS=--require x-key:{EITHER}",
        ),
        ("]#/../x.sh", "]#/../x.sh"),
        # Another one can hold a key, whatever it ends in.
        ('MYSQL_OPTS="-u root -phunter2"', "MYSQL_OPTS=(hidden)"),
        ("HOOK_PATH=/hooks/k3y", "HOOK_PATH=(hidden)"),
        ("script-shell = ./x.sh", "script-shell = ./x.sh"),
        ("//npm.example/:_authToken=k3y", "//npm.example/:_authToken=(hidden)"),
        # Which a name that only has such a one in it is not, nor is a key's.
        ("OLD_PASSWORD=sk-1", "OLD_PASSWORD=(hidden)"),
        ("FIELD_X=sk-1", "FIELD_X=(hidden)"),
        ("GIT_TOKEN=sk-1", "GIT_TOKEN=(hidden)"),
        ("GIT_SSH_KEY=k3y", "GIT_SSH_KEY=(hidden)"),
        ("NPM_CONFIG__AUTH=sk-1", "NPM_CONFIG__AUTH=(hidden)"),
        # A key can stand anywhere, and what looks like one can be a program.
        (f"send {'k3y' * 9} x.example", f"send {MORE} x.example"),
        (f"PORT=1\n/w/{'Tools1/' * 7}x", f"PORT=(hidden)\n{MORE}"),
        ("JAVA_OPTS=-Dkey.pass=k3y -Xmx1g", "JAVA_OPTS=-Dkey.pass=(hidden) -Xmx1g"),
        ("- token: 'k3y'", f"- token: {EITHER}"),
        ("remove-all-of-the-old-files x", "remove-all-of-the-old-files x"),
        ("if true; then export KEY=k3y; fi", "if true; then export KEY=(hidden); fi"),
        (f"{'K3y+/' * 13}==", MORE),
        ("NEXT_PUBLIC_SUPABASE_ANON_KEY=1", "NEXT_PUBLIC_SUPABASE_ANON_KEY=(hidden)"),
        ("NEXT_PUBLIC_SUPABASE_ANON_X = 1", f"NEXT_PUBLIC_SUPABASE_ANON_X = {MORE}"),
        ("NEXT_PUBLIC_SUPABASE_ANON_X: 1", f"NEXT_PUBLIC_SUPABASE_ANON_X: {MORE}"),
        (f"rm -rf /{'Users/sam/' * 5}", f"rm -rf /{'Users/sam/' * 5}"),
        ("", ""),
    ],
)
def test_the_values_go_and_the_code_stays(text, shown):
    assert without_values(text) == shown


@pytest.mark.parametrize(
    "text, shown",
    [
        ("A=sk-1 ./x.sh", "A=(hidden) ./x.sh"),
        ("A=sk-1;rm -rf old", "A=(hidden);rm -rf old"),
        ("A=sk-1\\\nrm -rf old", "A=(hidden)\\\nrm -rf old"),
        ("A=sk-1 # mine", "A=(hidden)"),
        # A value can be a command that another line runs.
        ("CLEAN='rm -rf old'\n$CLEAN", "CLEAN='rm -rf old'\n$CLEAN"),
        ("C=rm${IFS}-rf${IFS}old", "C=rm${IFS}-rf${IFS}old"),
        ("C=reboot", "C=reboot"),
        ("C=./x.sh", "C=./x.sh"),
        # Or a key.
        ("API_KEY=hunter", "API_KEY=(hidden)"),
        ("DB_PW=hunter\nMNEMONIC='a b c'", "DB_PW=(hidden)\nMNEMONIC=(hidden)"),
        # A blank after the `=`, and the next word is a program.
        ("true && API_TOKEN= ./x.sh", "true && API_TOKEN= ./x.sh"),
        ("true && X=token: reset-all", f"true && X=token: {EITHER}"),
        ("true && X=auth:bearer reset-all", "true && X=auth:bearer reset-all"),
        (
            "true && X=authorization:bearer reset-all",
            f"true && X=authorization:bearer {EITHER}",
        ),
        ("PATH=-Dpass=/../bin:$PATH", "PATH=-Dpass=/../bin:$PATH"),
        ("SMTP_PASSWORD='abcd efgh'", "SMTP_PASSWORD=(hidden)"),
        # What says what a program loads is shown whole.
        (f"PATH=/w/{'Tools1/' * 7}:$PATH", f"PATH=/w/{'Tools1/' * 7}:$PATH"),
        (f"PYTHONPATH=sk-{'k3y' * 9}", f"PYTHONPATH=sk-{'k3y' * 9}"),
        # A `#` in a word starts no comment, and `]` can be a program.
        ("]#/../bin/rm -rf old", "]#/../bin/rm -rf old"),
        ("PORT=1 ]#/../x.sh", "PORT=(hidden) ]#/../x.sh"),
        ("PORT=1;# mine\n]", "PORT=(hidden)\n]"),
        ("x\\\n#/../run", "x\\\n#/../run"),
        # What only a program that reads such a file takes for a setting.
        ("run = x9", "run = x9"),
        ("run: x", "run: x"),
        ("a.b=./run", "a.b=./run"),
        # A quotation that starts in a text which is fed to something takes no line with it.
        (
            "cat <<EOF\nAPI_KEY='\nEOF\nrm -rf old\n: ' x",
            f"cat <<EOF\nAPI_KEY={MORE} x",
        ),
        ("API_KEY='p@ss w0rd!'", "API_KEY=(hidden)"),
        ("API_KEY='a\nscripts/reset'", "API_KEY=(hidden)"),
        ("API_KEY='a\nscripts/reset'\nx", "API_KEY=(hidden)\nx"),
        ("x\nAPI_KEY='a\nscripts/reset'", f"x\nAPI_KEY={MORE}"),
        ("x\nAPI_KEY='a b'\nPIN=12", f"x\nAPI_KEY={MORE}\nPIN=(hidden)"),
        (f"C=./x {'k3y' * 9}", f"C=./x {MORE}"),
        ("ID=ab12cd34", "ID=(hidden)"),
        ("DB=postgres://sam:k3y@db/x", "DB=postgres://sam:(hidden)@db/x"),
        (f"H=https://x.example/{'K3y' * 8}", "H=https://x.example/(hidden)"),
    ],
)
def test_all_of_a_line_is_shown_where_the_file_is_run_as_code(text, shown):
    assert for_a_model(".env", text.encode(), runs=True) == shown


@pytest.mark.parametrize(
    "path, shown", [(".env", f"A={MORE}"), ("web/.envrc", "A=(hidden) ./x.sh")]
)
def test_one_of_direnvs_is_only_ever_run(path, shown):
    assert for_a_model(path, b"A=sk-1 ./x.sh") == shown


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
        (f"npm_{'k3y' * 12}", "(hidden)"),
        (f"'eyJ{'k3y' * 5}.{'k3y' * 5}.k3y'", "'(hidden)'"),
        ("https://x.example:443/a@b", "https://x.example:443/a@b"),
        ("'Authorization': 'Bearer ' + key", "'Authorization': 'Bearer ' + key"),
    ],
)
def test_a_password_that_goes_with_a_request_is_shown_in_no_file(text, shown):
    assert for_a_model(".git/config", text.encode()) == shown
    assert for_a_model("app.py", text.encode()) == shown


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
    files["app.py"] = "(hidden)"

    for path, hidden in files.items():
        told = for_a_model(path, text.encode())
        assert told is not None and told.endswith(shown.replace("*", hidden))


@pytest.mark.parametrize(
    "path, text, shown",
    [
        ("config.json", '{"password": "hunter2", "n": 1}', '{"password": "*", "n": 1}'),
        ("app.py", "PASSWORD: str = 'hunter2'", "PASSWORD: str = '*'"),
        ("app.py", "{'db_password': 'hunter2'}", "{'db_password': '*'}"),
        ("app.ts", 'const apiKey = "k3y-k3y"', 'const apiKey = "*"'),
        ("conftest.py", 'sign_in(password="hunter2")', 'sign_in(password="*")'),
        ("x.sh", "export DB_PASSWORD=hunter2", "export DB_PASSWORD=*"),
        ("x.sh", "mysql --password=hunter2 shop", "mysql --password=* shop"),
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
    ],
)
def test_what_is_set_under_a_passwords_name_is_shown_in_no_file(path, text, shown):
    shown = shown.replace("*", "(hidden)").replace("?", EITHER)

    assert for_a_model(path, text.encode()) == shown


@pytest.mark.parametrize(
    "path, text",
    [
        ("app.py", "connect(password=password, token=get_token())"),
        ("app.py", "token_type = 'bearer'\nmax_tokens = 4096\nkey = 'name'"),
        ("app.py", "password = f'{name}x'\nnext_token = ''"),
        ("x.sh", 'TOKEN=$(cat t)\nPASSWORD="$1"'),
        ("x.yml", "id-token: write\npersist-token: false\nsecret: ${SECRET}"),
        ("x.toml", "api_key = '(hidden)'"),
    ],
)
def test_and_what_is_no_password_is_shown(path, text):
    assert for_a_model(path, text.encode()) == text


@pytest.mark.parametrize("runs, hidden", [(True, EITHER), (False, "(hidden)")])
def test_json_that_a_shell_runs_quotes_nothing(runs, hidden):
    text = b'env SECRET= "wipe-all"'

    assert for_a_model("x.json", text, runs=runs) == f'env SECRET= "{hidden}"'


def test_one_on_a_line_of_its_own_can_be_a_command_in_any_code():
    text = b"# authorization: bearer\nwipe_all_data\n"

    assert for_a_model("x.rb", text) == f"# authorization: bearer\n{EITHER}\n"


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
    assert for_a_model("app.py", text.encode()) == text


@pytest.mark.parametrize(
    "text",
    [
        f"-----BEGIN RSA PRIVATE KEY-----\n{'Mi1/' * 16}\n-----END",
        f'{{"private_key": "-----BEGIN PRIVATE KEY-----\\n{"Mi1/" * 16}\\n-----END"}}',
        f"KEY = ('-----BEGIN PRIVATE KEY-----\\n'\n       '{'Mi1/' * 16}')",
        f"-----BEGIN EC PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\n\n{'Mi1/' * 16}",
        f"-----BEGIN PGP PRIVATE KEY BLOCK-----\n\n{'Mi1/' * 16}",
        f"KEY = (b'-----BEGIN PRIVATE KEY-----\\n'\n       b'{'Mi1/' * 16}')",
    ],
    ids=["file", "json", "code", "encrypted", "pgp", "bytes"],
)
def test_no_file_with_a_private_key_in_it_is_shown(text):
    """A mask over all of its lines could take others with it."""
    assert for_a_model("app.py", f"x = 1\n{text}\ny = 2".encode()) is None


@pytest.mark.parametrize(
    "path, left",
    [
        (".env", "API_KEY= DB_PASSWORD=;OUT=/tmp/w\nKEY=$(/tmp/v)"),
        ("run.sh", "API_KEY=/tmp/k DB_PASSWORD='/tmp /l';OUT=/tmp/w\nKEY=$(/tmp/v)"),
    ],
)
def test_what_a_key_is_set_to_is_no_place_but_for_a_command(path, left):
    text = "API_KEY=/tmp/k DB_PASSWORD='/tmp /l';OUT=/tmp/w\nKEY=$(/tmp/v)"

    assert for_its_places(path, text) == left


@pytest.mark.parametrize(
    "text, left",
    [
        ("_authToken = /tmp/k\nprefix = /tmp/w", "_authToken = \nprefix = /tmp/w"),
        ("{'token': '/tmp/k', 'x': '/tmp/w'}", "{'token': , 'x': '/tmp/w'}"),
        # To a shell the second word is a command.
        ("KEY= /tmp/x.sh", "KEY= /tmp/x.sh"),
        # A quotation takes no more than its line, but for a private key.
        ('echo "key: "\ncd /tmp/w\necho ""', 'echo "key: "\ncd /tmp/w\necho ""'),
        ('KEY="-----BEGIN A KEY-----\n/k3y\n-----"\nX=/tmp/w', "KEY=\nX=/tmp/w"),
        ("KEY='-----BEGIN A KEY-----\n/k3y\n-----'\nX=/tmp/w", "KEY=\nX=/tmp/w"),
    ],
)
def test_however_the_setting_is_written(text, left):
    assert for_its_places(".npmrc", text) == left


@pytest.mark.parametrize("runs", [True, False])
def test_nor_is_a_settings_file_with_one_that_is_not_in_quotes(runs):
    key = f"-----BEGIN PRIVATE KEY-----\n{'Mi1/' * 16}\n-----END PRIVATE KEY-----"

    assert for_a_model(".env", f"A=1\nKEY={key}".encode(), runs=runs) is None
    assert (
        for_a_model(".env", f"A=1\nKEY='{key}'".encode()) == "A=(hidden)\nKEY=(hidden)"
    )


@pytest.mark.parametrize("runs", [True, False])
def test_what_is_hidden_is_seen_and_takes_no_line_with_it(runs):
    """Whatever stands on a line, something of that line is shown."""
    parts = (
        "k3y" * 14,
        f"sk-{'k3y' * 9}",
        "authorization: k3yk3yk3y",
        "/A1/x" * 9,
        "x",
    )
    lines = [f"{a} {b}" for a in parts for b in parts]

    for path in (".env", "x.sh"):
        shown = for_a_model(path, "\n".join(lines).encode(), runs=runs)
        assert shown is not None and len(shown.split("\n")) == len(lines)


@pytest.mark.parametrize(
    "text",
    [
        "A=" + '"x' * 30_000,
        "A='x\nB=\"y\n" * 6_000,
        " \t" * 32_000 + "A",
        "a/" * 32_000 + "1A",
        "a.b-c" * 12_000,
        "A=1;" * 16_000,
        "A=1 " * 16_000 + "x",
        "https://a:" * 6_000,
        "{[," * 20_000,
        "key" * 20_000,
        "-----BEGIN PRIVATE KEY-----" * 2_000,
        "-----BEGIN PRIVATE KEY-----" + "abcd: \n" * 9_000,
        "sk-" * 20_000,
        "curl " * 12_000,
        "x-key-" * 10_000,
        " -u a:" * 10_000,
        "eyJ" * 20_000,
    ],
    ids=(
        "quotes lines spaces slashes names settings words addresses brackets keys begins"
        " fields kinds requests headers users shapes"
    ).split(),
)
def test_a_long_file_takes_no_time(text):
    started = time.thread_time()

    without_values(text)
    for_a_model("app.py", text.encode())

    assert time.thread_time() - started < 5
