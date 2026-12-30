"""Which places outside the chat's folders a judge hears of."""

import time

import pytest

from backend.copilot.gate.changed_on_disk import Look
from backend.copilot.gate.local_pc_harness_test import MAC, WINDOWS, Disk
from backend.copilot.gate.places_outside import places_outside


def _told(
    command: str,
    files: dict[str, str] | None = None,
    root: str = MAC,
    look: Look = Look(),
) -> list[str]:
    """Those that only the shell knows have a mark."""
    disk = Disk(root)
    by_path = {disk.at(name): text for name, text in (files or {}).items()}
    places = places_outside(command, by_path, disk.app(), look)
    return [*places.outside, *(f"? {place}" for place in places.unknown)]


@pytest.mark.parametrize(
    "command, places",
    [
        ("cd /tmp/w && pytest -q", ["/tmp/w"]),
        ("(cd .. && make)", [".."]),
        ("make -C ../x", ["../x"]),
        ("make -C../x", ["../x"]),
        ("npm --prefix /tmp/w test", ["/tmp/w"]),
        ("pytest /tmp/w/ tests", ["/tmp/w/"]),
        (
            "PYTHONPATH=/tmp/a:/tmp/b pytest --rootdir=/tmp/c",
            ["/tmp/a", "/tmp/b", "/tmp/c"],
        ),
        ("PYTHONPATH=a:/tmp/w pytest", ["/tmp/w"]),
        ("PYTHONPATH=a%b:/tmp/w pytest", ["/tmp/w"]),
        ("X=https://x.example:/tmp/w make", ["/tmp/w"]),
        ("gcc -isystem/tmp/w a.c", ["/tmp/w"]),
        ('cd "/tmp/two words" && make', ["/tmp/two words"]),
        ('bash -c "cd /tmp/w && pytest"', ["/tmp/w"]),
        ('cd "/tmp/bin/two words"', ["/tmp/bin/two words"]),
        ("cd src/../../x", ["src/../../x"]),
        ("cd ./.. && make", ["./.."]),
        ("cd /t''mp/w && make", ["/tmp/w"]),
        ('cd "$HOME"/work && make', ["$HOME/work"]),
        ("cd {/tmp/w,} && make", ["/tmp/w"]),
        (r"cd \/tm\p/w && make", ["/tmp/w"]),
        ("cd .\\\n./w && make", ["../w"]),
        ("make -C </tmp/w", ["/tmp/w"]),
        ("cd ~/work/api && pytest", ["~/work/api"]),
        ('cp a "$HOME/Documents/"', ["$HOME/Documents/"]),
        ("cd /opt/shop && make", ["/opt/shop"]),
        ("cd //tmp/w && make", ["//tmp/w"]),
        ("cd /dev/shm/w && make", ["/dev/shm/w"]),
        ("cd /tmp/bin/w && make", ["/tmp/bin/w"]),
        ("cd /tmp/w.exe && make", ["/tmp/w.exe"]),
        ("cd / && make", ["/"]),
        ("cd && make", ["~"]),
        ("(cd; make)", ["~"]),
        ('bash -c "cd && make"', ["~"]),
        ("cd - && make", ["$OLDPWD"]),
        ("pytest /???/?/", ["/???/?/"]),
        # In quotes, where nothing else is in them.
        ('pytest "/run/user/1000/w"', ["/run/user/1000/w"]),
        ('PYTHONPATH="/var/lock/w" pytest', ["/var/lock/w"]),
        ('git -c core.hooksPath="/w/hooks" commit', ["/w/hooks"]),
        ('pytest "/media/sam/USB (1)/w"', ["/media/sam/USB (1)/w"]),
        ("bash -c 'pytest /data/w/'", ["/data/w/"]),
        ("bash <<EOF\nPYTHONPATH=/data/w pytest\nEOF", ["/data/w"]),
        # After a program that is told of by its path.
        (
            "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m pytest"
            " -c /tmp/w/pytest.ini",
            ["/tmp/w/pytest.ini"],
        ),
        ('bash -c "/usr/bin/make -f /tmp/w/bin/x"', ["/tmp/w/bin/x"]),
        ("/usr/bin/bash -c 'pytest /data/w/'", ["/data/w/"]),
        ("CI=1 '/usr/bin/bash' -c 'pytest /data/w/'", ["/data/w/"]),
        ("X=${HOME}/w /usr/bin/make", ["${HOME}/w"]),
        # A name for where files are kept.
        ("pytest $TMPDIR", ["$TMPDIR"]),
        ("PYTHONPATH=$TMPDIR pytest", ["$TMPDIR"]),
        ("cd $TMPDIR && make", ["$TMPDIR"]),
        ("pytest ${X:-/tmp/w}", ["/tmp/w", "? ${X:-/tmp/w}"]),
        ("pytest /tmp/${X}", ["/tmp/${X}", "? ${X}"]),
        ("pytest {a,/tmp/${X}}/w", ["/tmp/${X}}/w", "? ${X}"]),
        ('cat "${X:-$HOME/w}/x.sh"', ["$HOME/w/x.sh"]),
        # What a command prints.
        ("pytest $(printf /tmp/w)", ["/tmp/w", "? $(printf /tmp/w)"]),
    ],
)
def test_a_place_outside_is_told(command, places):
    assert _told(command) == places


@pytest.mark.parametrize(
    "command, places",
    [
        ('cd "$DIR" && pytest', ["$DIR"]),
        ("make -C ${DIR}/x", ["${DIR}/x"]),
        ("make -C$DIR", ["$DIR"]),
        ("cd -P -- $DIR && make", ["$DIR"]),
        ("cd -P -P -P -P -P -P $DIR && make", ["$DIR"]),
        ("env --chdir=$DIR make", ["$DIR"]),
        ("bash <<EOF\ncd $DIR && make\nEOF", ["$DIR"]),
        ("cat <<EOF\nx\nEOF\ncd $DIR && make", ["$DIR"]),
        ('cat <<< "x"\ncd $DIR && make', ["$DIR"]),
        ('cd "$(cat .workdir)" && make', ["$(cat .workdir)"]),
        ("cd `cat .workdir`", ["`cat .workdir`"]),
        ('cd "$(cat "$(cat a)")" && make', ['$(cat "$(cat a)")']),
        ('W=$(cat .workdir); cd "$W" && make', ["$W"]),
        ('W="a $(cat .workdir)"; cd "$W" && make', ["$W"]),
        ("for d in $(ls); do cd $d; done", ["$d"]),
        ("DIR=src; DIR=$(cat .workdir); cd $DIR && make", ["$DIR"]),
        ("DIR=src; DIR+=x; cd $DIR && make", ["$DIR"]),
        ("DIR=src; read DIR < x; cd $DIR && make", ["$DIR"]),
        ("DIR=src..; cd ${DIR#src} && make", ["${DIR#src}"]),
        ("# DIR=src\ncd $DIR && make", ["$DIR"]),
        # For a tool that loads files, also where it goes to none.
        ("pytest -q $DIR", ["$DIR"]),
        ('PYTHONPATH="$DIR/lib" pytest', ["$DIR/lib"]),
        ('pytest "$(cat .workdir)"', ["$(cat .workdir)"]),
        ("CI=1 /usr/bin/env python3 -m pytest $DIR", ["$DIR"]),
        ("cat a | xargs -n1 bash $DIR/x.sh", ["$DIR/x.sh"]),
        ("cat a | xargs -I{} sh -c '$DIR/x.sh {}'", ["$DIR/x.sh"]),
        ("cat a | xargs -I {} sh -c '$DIR/x.sh {}'", ["$DIR/x.sh"]),
        ("timeout 60 nice -n 5 pytest $DIR", ["$DIR"]),
        ('export PYTHONPATH="src:$DIR"; pytest', ["$DIR"]),
        ("NODE_OPTIONS=$X; export NODE_OPTIONS; npm test", ["$X"]),
        ("eval $X", ["$X"]),
        # And for any other program that is not known to run nothing.
        ("coverage run -m pytest $D", ["$D"]),
        ("git -c core.hooksPath=$H commit", ["$H"]),
        ("awk -f $F x.txt", ["$F"]),
        ("osascript $F", ["$F"]),
        ('NODE_OPTIONS="--require $X/x.js" npm test', ["$X/x.js"]),
        ("bash -c 'cd web && pytest $1' _ x", ["$1"]),
        ("D=src true; cd $D && pytest", ["$D"]),
    ],
)
def test_so_is_one_that_only_the_shell_knows(command, places):
    assert _told(command) == [f"? {place}" for place in places]


@pytest.mark.parametrize(
    "command",
    [
        # The command says what it is.
        "for d in a b; do (cd $d && make); done",
        "DIR=src; cd $DIR && make",
        'OUT="dist"; cp a.js "$OUT/a.js"',
        "HERE=$(pwd); cd src && make; cd $HERE && pytest",
        # Inside.
        "pytest -q tests/test_app.py",
        f"cd {MAC}/tests && pytest",
        f'cd "{MAC}/two words" && pytest',
        "cd ~/shop/tests && pytest",
        "cd $PWD/tests && pytest",
        "cd $(pwd)/tests && pytest",
        f"cd /{MAC}/tests && pytest",
        "cd src/.. && pytest",
        # From where the command is by then.
        "cd web && pytest ../shared/tests",
        "cd web/app && npx tsc -p ../../shared",
        "cd web/app && npm test 2>&1 | tail -5 && cd ../.. && pytest",
        "cd web && cd .. && cd web && pytest ../shared",
        "cd web && npm test && pytest ../shared; echo done",
        "cd web && make && cd - && pytest",
        # A tool that loads none, or that gets no place.
        'echo "$NAME" && kill $PID && git commit -m "$(cat msg)"',
        "VERSION=$(cat VERSION) && echo $VERSION | tee v.txt",
        "node -e 'console.log(`${1 + 1} $x`)'",
        "python -c \"x = '/api/users'\"",
        "PATH=bin:$PATH pytest",
        'sed -i "s/$A/$B/" x.txt && awk -v x="$X" x.txt',
        "python app.py $? $((1 + 2))",
        "PATH=$PATH:${PATH} pytest",
        # No path, or an installed program's.
        "/usr/bin/env python3 app.py > /dev/null",
        "/opt/homebrew/bin/npm test",
        "CI=1 sudo /usr/sbin/tool x",
        "curl https://x.example:8080/a/b -o a.html",
        "git clone git@x.example:sam/shop.git",
        "echo '<p>a</p>' > a.html",
        "node -e '// a / b'",
        "git diff HEAD~2 @~1 && git show @~",
        "[[ $a =~ ^b ]] && make",
        "sed -n '/^export/,/^}/p' src/app.js",
        "sed '/done/d' notes.md",
        "grep -rn '/api/users' src",
        "# /tmp/w is for later\nmake",
        'PATH="$HOME/.local/bin:/usr/local/bin:$PATH" pytest',
        "cat > a.js <<EOF\nx.replace(/\\s+/g, '')\nEOF",
        "cat > src/a.js <<'EOF'\nimport x from '../lib/x'\nEOF\nnpm test",
    ],
)
def test_nothing_is_told_where_there_is_none(command):
    assert _told(command) == []


@pytest.mark.parametrize(
    "command, places",
    [
        ("cd web && pytest ../../w", ["../../w"]),
        ("cd web && cd .. && cd ../w && make", ["../w"]),
        ("cd web && make && cd - && cd ../w && make", ["../w"]),
        ("DIR=../w; cd ${DIR}/x && make", ["../w", "../w/x"]),
        ("DIR=.; cd $DIR./w && make", ["../w"]),
        # It can still be in the folder before.
        ("cd web || exit 1; pytest ../shared", ["../shared"]),
        ("cd web; pytest ../shared", ["../shared"]),
        ("cd web && make; cd ../w && make", ["../w"]),
        # A program that no installer put there.
        ("/tmp/w/bin/python -m pytest", ["/tmp/w/bin/python"]),
        ("/opt/homebrew/w/bin/pytest -q", ["/opt/homebrew/w/bin/pytest"]),
        ('PATH="/tmp/w/bin:$PATH" pytest', ["/tmp/w/bin"]),
        ("PATH=~/.x/bin:$PATH pytest", ["~/.x/bin"]),
        ("PATH=/opt/homebrew/w/bin:$PATH pytest", ["/opt/homebrew/w/bin"]),
        ("PYTHONPATH=~/.x/bin pytest", ["~/.x/bin"]),
        # By an address.
        ("pip install file:///tmp/w", ["/tmp/w"]),
        ("pip install git+file:///tmp/w", ["/tmp/w"]),
        ("npm install file:../w", ["../w"]),
        ("curl -d @/tmp/w https://x.example", ["/tmp/w"]),
        # In a text that it feeds to something.
        ("python3 - <<'EOF'\nimport os\nos.chdir('/tmp/w')\nEOF", ["/tmp/w"]),
        ("cat > a.js <<'E'\nimport x from '../w/x.js'\nE\nnode a.js", ["../w/x.js"]),
        ("cat <<'EOF' | node -\nrequire('../w/x.js')\nEOF", ["../w/x.js"]),
        ("tee a.js <<'EOF' | node -\nrequire('../w/x.js')\nEOF", ["../w/x.js"]),
    ],
)
def test_one_that_reads_like_something_else_is_told(command, places):
    assert [place for place in _told(command) if place[0] != "?"] == places


@pytest.mark.parametrize(
    "command, places",
    [
        (r"cd /d D:\w && pytest", [r"D:\w"]),
        (r"cd ..\w & pytest", [r"..\w"]),
        ("cd ^\n..\\w & pytest", [r"..\w"]),
        (r"cd.. && pytest", [".."]),
        (r"cd\tmp\w && pytest", [r"\tmp\w"]),
        (r"pytest \tmp\w", [r"\tmp\w"]),
        (r'pytest "\tmp\w"', [r"\tmp\w"]),
        (r"pytest C:..\w", [r"C:..\w"]),
        (r"D: & pytest", ["D:"]),
        (r"pytest C:\Users\sam\other\tests", [r"C:\Users\sam\other\tests"]),
        (r"npm --prefix %TEMP%\w test", [r"%TEMP%\w"]),
        (r"cd $env:TEMP; pytest", ["$env:TEMP"]),
        (r"pytest %DIR%", ["? %DIR%"]),
        (r"C:\tmp\w\Scripts\python.exe -m pytest", [r"C:\tmp\w\Scripts\python.exe"]),
        (r"cd C:\tmp\w.exe && pytest", [r"C:\tmp\w.exe"]),
        (r'C:\Windows\System32\cmd.exe /c "pytest \tmp\w"', [r"\tmp\w"]),
        ("pip install file:///C:/tmp/w", ["C:/tmp/w"]),
        (r"cd %USERPROFILE%\shop\tests && pytest", []),
        (rf"cd {WINDOWS}\tests && pytest", []),
        (rf"cd {WINDOWS.lower()}\tests && pytest", []),
        (r'"C:\Program Files\nodejs\node.exe" server.js /c /s', []),
        (r"cd web && pytest ..\shared", []),
        (r"cd && pytest", []),
    ],
)
def test_on_windows(command, places):
    assert _told(command, root=WINDOWS) == places


@pytest.mark.parametrize("is_a_project", [True, False])
def test_the_projects_folder_is_the_chats_only_where_that_has_gits(is_a_project):
    top, look = "$(git rev-parse --show-toplevel)", Look(is_a_project=is_a_project)

    here = _told(f'cd "{top}/src" && make', look=look)
    above = _told(f'cd "{top}"/.. && make', look=look)
    not_only = _told(f'cd "{top}$(cat .x)" && make', look=look)

    assert here == ([] if is_a_project else [f"? {top}/src"])
    assert above == ([f"{MAC}/.."] if is_a_project else [f"? {top}/.."])
    assert [place[0] for place in not_only] == ["?"]


@pytest.mark.parametrize(
    "command, places",
    [
        ("pytest a/..", ["a/.."]),
        ("cd a && pytest ..", [".."]),
        ("cd a/b && pytest ..", []),
        ("pytest b/..", []),
        ("pytest a/x", []),
    ],
)
def test_up_from_a_link_is_not_where_it_reads(command, places):
    assert _told(command, look=Look(links=[f"{MAC}/a"])) == places


@pytest.mark.parametrize(
    "command, places",
    [
        ("cd a && pytest", ["a"]),
        ("cd web && pytest ../a/tests", ["../a/tests"]),
        ("pytest a/tests -q", ["a/tests"]),
        ("PYTHONPATH=src:a pytest", ["a"]),
        ("pytest ab a.py", []),
    ],
)
def test_a_link_that_leads_outside_is_a_place_outside(command, places):
    assert _told(command, look=Look(ways_out=[f"{MAC}/a"])) == places


@pytest.mark.parametrize(
    "root, is_one", [(MAC, True), (WINDOWS, True), ("/home/sam/shop", False)]
)
def test_a_link_is_found_in_another_case_where_that_makes_no_difference(root, is_one):
    disk = Disk(root)
    leads_out, is_a_link = Look(ways_out=[disk.at("a")]), Look(links=[disk.at("a")])

    assert _told("cd A && make", root=root, look=leads_out) == (["A"] if is_one else [])
    up = _told("cd A && make -C ..", root=root, look=is_a_link)
    assert up == ([".."] if is_one else [])


def test_the_files_that_go_with_it_can_go_there_as_well():
    text = '#!/bin/sh\ncd "$(dirname "$0")"\ncd /tmp/w && pytest\n'
    package = '{"scripts": {"start": "cd ../api && node ."}}'
    long = "# x\n" * 9_000 + "test:\n\tcd /tmp/v && pytest\n"
    files = {"x.sh": text, "package.json": package, "Makefile": long}

    assert _told("npm start", files) == ["/tmp/w", "../api", "/tmp/v"]


@pytest.mark.parametrize(
    "name, text, places",
    [
        # From the folder that it is in, as it says or as the tool goes there.
        ("web/package.json", '{"scripts": {"start": "cd ../api && node ."}}', []),
        ("web/tsconfig.json", '{"extends": "../tsconfig.json"}', []),
        ("scripts/x.sh", 'cd "$(dirname "$0")"\ncd ..\nmake', []),
        ("scripts/x.sh", '. "$(dirname "$0")/lib.sh"\nROOT="$HERE/.."\ncd "$ROOT"', []),
        ("scripts/a.js", "const c = require('../src/config')", []),
        ("scripts/a.ts", "import { c } from '../src/config'\nimport '../x.css'", []),
        ("scripts/a.js", 'path.join(__dirname, "..", "dist")', []),
        ("tools/a.py", "from .. import b\nHERE = Path(__file__).parent / '..'", []),
        # But that leads out of the chat's.
        ("package.json", '{"dependencies": {"a": "file:../a"}}', ["../a"]),
        ("go.mod", "replace x.example/a => ../a", ["../a"]),
        ("a.js", "require('../w/x')", ["../w/x"]),
        ("scripts/a.js", "require('../../w/x')", ["../../w/x"]),
        ("a.js", 'path.join(__dirname, "..", "w")', [".."]),
        # And from where the command starts, where it says nothing.
        ("scripts/x.sh", "cd ../w && pytest", ["../w"]),
        ("scripts/x.sh", 'echo "$(dirname "$0")"\ncd ../w && pytest', ["../w"]),
        ("tools/a.py", 'print(__file__)\nos.chdir("../w")', ["../w"]),
        ("tools/a.py", 'os.chdir("../w")', ["../w"]),
        ("scripts/x.sh", "cd ../w && pytest  # not by dirname", ["../w"]),
        # A build file that make is given from elsewhere.
        ("tools/ci/Makefile", "test:\n\tcd ../../w && make", ["../../w"]),
        ("x.sh", "PYTHONPATH=/data/w pytest", ["/data/w"]),
        ("x.sh", "make\npytest '/data/w/' | grep '/api/users'", ["/data/w/"]),
        ("Makefile", "include /data/w/x.mk", ["/data/w/x.mk"]),
        # Settings that are run.
        (".env", "PORT=1\n. /etc/w/x.sh", ["/etc/w/x.sh"]),
        ("pytest.ini", "testpaths = /workspace/w", ["/workspace/w"]),
        # A home folder, and others where files are kept.
        ("x.sh", "cd ~ && make\ncd $TMPDIR\n", ["~", "$TMPDIR"]),
        ("x.sh", 'W="$HOME/w"\ncd "$W"', ["$HOME/w"]),
        ("x.sh", 'cat "${X:-${HOME}/w}"', ["${HOME}/w"]),
        ("x.sh", 'W="$(cd /tmp/w && pwd)"\ncd "$W"', ["/tmp/w"]),
        ("x.sh", "#!/tmp/w/bin/python\nx = 1", ["/tmp/w/bin/python"]),
        ("x.sh", "#!/opt/homebrew/bin/python3\nx = 1", []),
        ("x.c", '#include "../w/x.h"', ["../w/x.h"]),
        ("a.py", "sys.path.insert(0, '/tmp/w')", ["/tmp/w"]),
        ("a.py", "subprocess.run('cd /w && make', shell=True)", ["/w"]),
        ("Makefile", "test:\n\tcd && make\n", ["~"]),
        # None of these is a place.
        ("package.json", '{"dependencies": {"a": "~5.0.27"}, "//tmp": "why"}', []),
        ("a.js", 'app.get("/api/users", (_, res) => res.redirect("/home"))', []),
        ("a.js", r"s.replace(/\s+/g, '').split('/')", []),
        ("Makefile", "app: $(OUT)/app.js\n\tcp $(OUT)/app.js $(DEST)/\n", []),
        ("x.sh", 'export PATH="$PATH:$HOME/.local/bin"\n"$ROOT/bin/x" ~5', []),
        ("x.sh", 'cd "$ROOT" && pytest "$1"', []),
        ("x.sh", "#!/usr/bin/env bash\n/opt/homebrew/bin/npm test > /dev/null", []),
        ("x.sh", "# See ~/notes/x.md, or /tmp/w\nmake", []),
        ("x.sh", "cat <<EOF\n<h3>Shop</h3>\nEOF", []),
        ("nginx.conf", "location /api/ { }", []),
        ("vercel.json", '{"rewrites": [{"source": "/api/users"}]}', []),
    ],
)
def test_in_a_file_a_word_is_a_place_only_where_people_keep_files(name, text, places):
    assert _told("run it", {name: text}) == places


def test_a_script_starts_where_the_command_goes_first():
    files = {"web/x.sh": "cd ../api && make"}

    assert _told("cd web && ./x.sh", files) == []
    assert _told("web/x.sh", files) == ["../api"]


def test_home_is_no_place_where_the_chat_is_at_home():
    assert _told("cd && ls ~/x", root="/Users/sam") == []


def test_a_folder_of_another_kind_has_no_home():
    assert _told("cd ~/x && make", root="/srv/shop") == ["~/x"]


@pytest.mark.parametrize(
    "text",
    [
        "/a:" * 20_000,
        '"' * 60_000,
        "$a/" * 20_000,
        "../" * 20_000,
        "cd $a;" * 10_000,
        "a=b;" * 15_000,
        "a=" * 30_000,
        ";/a/bin/" * 7_000,
        ";C:\\a" * 10_000,
        "for a in " * 7_000,
        "cd a/b/c/d/e/f&&" * 3_000,
        "import" + " " * 60_000,
        "$(" * 30_000 + ")" * 30_000,
        "$(a)" * 15_000,
        "`" * 60_000,
        "$__0__" * 10_000,
        "$(echo $___0__)" * 4_000,
        "-a" * 30_000,
        "python " * 8_000,
        "PATH=/opt/homebrew/opt/" * 2_500,
        "a=/x/y/z; " + "$a" * 20_000,
        "(" * 30_000,
        "/System/Library/a" * 4_000,
        '"' + "/Applications/a b.app/Contents" * 2_000,
        "`a=" * 20_000,
        '\nA="' * 15_000,
        "-cd " * 30_000,
        "{-" * 45_000,
        "=${a" * 15_000,
        "\n" * 60_000,
    ],
    ids=(
        "lists quotes variables up folders settings equals programs drives loops deep"
        " blanks nested outputs backticks names itself options tools paths put brackets"
        " mac apps starts assignments goes flags names lines"
    ).split(),
)
def test_a_long_command_takes_no_time(text):
    started = time.thread_time()

    _told(text, {"x.sh": text})

    assert time.thread_time() - started < 5
