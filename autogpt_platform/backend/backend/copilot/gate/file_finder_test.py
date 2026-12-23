"""The files a shell command runs, which the supervisor reads with the command."""

import posixpath
import threading
from unittest.mock import Mock

import pytest

from backend.copilot.gate import file_finder
from backend.copilot.gate.file_finder import (
    RunTargets,
    run_targets,
    run_targets_in_time,
)
from backend.copilot.gate.shell_commands import resolve_path

_HOME = "/home/user"
_W = f"{_HOME}/workspace"
# Where a shell looks for a script given by its name alone: what a command's PATH holds,
# and what stock login files and sudo add.
_ON_PATH = [
    f"{_HOME}/.local/bin",
    f"{_HOME}/bin",
    "/usr/local/bin",
    "/usr/bin",
    "/bin",
    "/usr/sbin",
    "/sbin",
    "/usr/local/sbin",
    "/snap/bin",
]


@pytest.mark.parametrize(
    "command, paths",
    [
        ("bash ~/workspace/x.sh", [f"{_W}/x.sh"]),
        ("cd workspace && python3 run.py --fast", [f"{_W}/run.py"]),
        # Behind `||`, it runs where the `cd` that failed was.
        ("cd app || bash clone.sh", [f"{_HOME}/clone.sh"]),
        # After a symlink, `..` is not the folder before it; `cd` goes by the name.
        (
            "bash link/../x.sh; cd link/..; ./y.sh",
            [f"{_HOME}/link/../x.sh", f"{_HOME}/y.sh"],
        ),
        ("./deploy.sh prod", [f"{_HOME}/deploy.sh"]),
        ("./x.sh && cd a && ./x.sh", [f"{_HOME}/x.sh", f"{_HOME}/a/x.sh"]),
        (
            "source $HOME/env.sh; . ${HOME}/more.sh",
            [f"{_HOME}/env.sh", f"{_HOME}/more.sh"],
        ),
        ("bash < x.sh", [f"{_HOME}/x.sh"]),
        ("bash <> x.sh", [f"{_HOME}/x.sh"]),
        (f"cat > {_W}/x.sh <<'EOF'\nit's fine\nEOF\nbash {_W}/x.sh", [f"{_W}/x.sh"]),
        # An option's value is never taken for the script.
        ("sh -e ./setup.sh", [f"{_HOME}/setup.sh"]),
        ("bash -o posix x.sh", [f"{_HOME}/x.sh"]),
        ("bash -euo pipefail x.sh", [f"{_HOME}/x.sh"]),
        ("bash --rcfile rc x.sh", [f"{_HOME}/x.sh"]),
        ("python -W ignore x.py", [f"{_HOME}/x.py"]),
        ("python3.12 -X dev -u x.py", [f"{_HOME}/x.py"]),
        ("python3.9.1 x.py", [f"{_HOME}/x.py"]),
        ("python -Wignore x.py", [f"{_HOME}/x.py"]),
        ("node --require y x.js", [f"{_HOME}/x.js"]),
        # A module an option loads runs too, unless it is a package's.
        (
            "node -r ./hook.js --max-old-space-size=4096 -r dotenv/config app.js",
            [f"{_HOME}/hook.js", f"{_HOME}/app.js"],
        ),
        (
            "node --test --import=./a.mjs --test-reporter ./b.mjs --test-reporter=dot c.mjs",
            [f"{_HOME}/a.mjs", f"{_HOME}/b.mjs", f"{_HOME}/c.mjs"],
        ),
        ("node -r ./hook.js -e 'x()'", [f"{_HOME}/hook.js"]),
        # Of these options, one takes a path whatever it looks like.
        (
            "node --test --test-global-setup=setup --test-global-setup b.js c.mjs",
            [f"{_HOME}/setup", f"{_HOME}/b.js", f"{_HOME}/c.mjs"],
        ),
        # Node and its like find a file without the end of its name.
        ("node server", [f"{_HOME}/server", f"{_HOME}/server.js"]),
        ("tsx watch src/index.ts", [f"{_HOME}/src/index.ts"]),
        ("ts-node -P tsconfig.json x.ts", [f"{_HOME}/x.ts"]),
        ("ruby -I lib -rjson x.rb", [f"{_HOME}/x.rb"]),
        ("perl -Mstrict -w x.pl", [f"{_HOME}/x.pl"]),
        # Ruby's `-v` turns on warnings and still runs the script.
        ("ruby -v x.rb", [f"{_HOME}/x.rb"]),
        ("php -d display_errors=1 -f x.php", [f"{_HOME}/x.php"]),
        # Prefixes and their options.
        ("sudo -u root bash x.sh", [f"{_HOME}/x.sh"]),
        ("timeout -s KILL 30 python x.py", [f"{_HOME}/x.py"]),
        ("FOO=1 env -u BAR nice -n 5 node app.js", [f"{_HOME}/app.js"]),
        (
            "/usr/bin/env bash x.sh; /usr/bin/time -v ./y.sh",
            [f"{_HOME}/x.sh", f"{_HOME}/y.sh"],
        ),
        ("builtin source x.sh; command . y.sh", [f"{_HOME}/x.sh", f"{_HOME}/y.sh"]),
        # `--` ends the options of either, and a lone `-` a shell's.
        ("curl https://example.com | bash -s - --yes; bash - x.sh", [f"{_HOME}/x.sh"]),
        ("env -- bash -- x.sh", [f"{_HOME}/x.sh"]),
        # Parentheses in a heredoc body, quotes or ${VAR} are not groups.
        (
            f"cat > {_W}/d.py <<'PY'\nprint(len([r for r in rows]))\nPY\npython {_W}/d.py",
            [f"{_W}/d.py"],
        ),
        ("bash x.sh '(literal)'", [f"{_HOME}/x.sh"]),
        # Code on stdin is the file that runs; a redirect after the script is not.
        ("python - < x.py", [f"{_HOME}/x.py"]),
        # A named script wins over stdin, which is then its data.
        ("bash < data.txt x.sh", [f"{_HOME}/x.sh"]),
        ("python x.py < data.csv > out.log 2>&1", [f"{_HOME}/x.py"]),
        ("echo ${HOME}; bash x.sh", [f"{_HOME}/x.sh"]),
        # `-s` and a lone `-` read the code from stdin; the words after are arguments.
        ("bash -s < x.sh", [f"{_HOME}/x.sh"]),
        ("bash -s prod < x.sh", [f"{_HOME}/x.sh"]),
        ("sh -es < x.sh", [f"{_HOME}/x.sh"]),
        ("python -u - data.csv < x.py", [f"{_HOME}/x.py"]),
        ("bash <<EOF x.sh\nhi\nEOF", [f"{_HOME}/x.sh"]),
        ("node - --fast < x.js", [f"{_HOME}/x.js"]),
        # A `<<` in quotes or a comment opens no heredoc, and `#` inside a word
        # starts no comment.
        ("echo '<<EOF here'\nbash x.sh", [f"{_HOME}/x.sh"]),
        ('echo "a\n<<EOF here"\nbash x.sh', [f"{_HOME}/x.sh"]),
        ("echo hi # <<EOF\nbash x.sh", [f"{_HOME}/x.sh"]),
        ("echo a#; bash x.sh", [f"{_HOME}/x.sh"]),
        # A heredoc's body starts after the whole command line, `\` continuation included.
        ("cat <<EOF \\\n; bash x.sh\nbody\nEOF", [f"{_HOME}/x.sh"]),
        # A redirect before the script is not its name.
        ("bash > out x.sh", [f"{_HOME}/x.sh"]),
        ("bash 2> err x.sh &> log", [f"{_HOME}/x.sh"]),
        # Arithmetic `<<` is a shift, so the run after it is still found.
        ("echo $((1 << 2))\nbash x.sh", [f"{_HOME}/x.sh"]),
        ("(( n = 1 << 2 ))\nbash x.sh", [f"{_HOME}/x.sh"]),
        # A substitution or a brace expansion beside a run does not hide it.
        ('python x.py --out "$(date)"', [f"{_HOME}/x.py"]),
        ("n=$(wc -l < a); head -$((n-1)) a > b; ./x.sh", [f"{_HOME}/x.sh"]),
        ("rm -rf out/{js,css}; bash x.sh", [f"{_HOME}/x.sh"]),
        # Every test file named runs, in whichever order the options come.
        (
            "node --test --test-name-pattern 'a b' a.test.mjs b.test.js",
            [f"{_HOME}/a.test.mjs", f"{_HOME}/b.test.js"],
        ),
        ("node --test a.test.mjs --test-only", [f"{_HOME}/a.test.mjs"]),
        # Whatever its name; a folder without its slash is then read, and fails.
        ("node --test checks a.txt", [f"{_HOME}/checks", f"{_HOME}/a.txt"]),
        # Shell code in the command runs files too, from the folder it starts in.
        ("cd app && nohup sh -c './run.sh > log' &", [f"{_HOME}/app/run.sh"]),
        ('bash -lc "cd /srv && node app.js"', ["/srv/app.js"]),
    ],
)
def test_a_direct_run_names_the_file(command, paths):
    targets = run_targets(command)
    assert _off_path(targets) == paths
    assert targets.unclear == []


def _off_path(targets: RunTargets) -> list[str]:
    return [path for path in targets.paths if posixpath.dirname(path) not in _ON_PATH]


@pytest.mark.parametrize(
    "command",
    [
        "source x.sh",
        "builtin . x.sh 1",
        "bash -e x.sh",
        "sh -- x.sh > log",
        "bash -c 'source x.sh'",
    ],
)
def test_a_shell_may_find_a_script_given_by_its_name_alone_on_path(command):
    """`source` looks there first, and one in its folder is then not what runs."""
    paths = [f"{folder}/x.sh" for folder in [_HOME, *_ON_PATH]]
    assert run_targets(command) == RunTargets(paths=paths)


@pytest.mark.parametrize(
    "command",
    ["source ./x.sh", "bash ~/x.sh", "bash < x.sh", "python3 x.sh", "node x.sh"],
)
def test_nothing_else_is_looked_for_on_path(command):
    assert run_targets(command) == RunTargets(paths=[f"{_HOME}/x.sh"])


@pytest.mark.parametrize(
    "command, folders",
    [
        ("export PATH=/opt/t:$PATH; source x.sh", [_HOME, "/opt/t"]),
        ('PATH="${PATH}:$HOME/t" bash x.sh', [_HOME, f"{_HOME}/t"]),
        ("PATH+=:~/t; bash -c 'bash x.sh'", [_HOME, f"{_HOME}/t"]),
        ("cd a && PATH=t:$PATH && source x.sh", [f"{_HOME}/a", f"{_HOME}/a/t"]),
        # On its next turn, the loop finds it there.
        ("for i in 1 2; do . x.sh; PATH=/opt/t; done", [_HOME, "/opt/t"]),
        ("bash x.sh; bash -c 'PATH=/opt/t:$PATH; bash x.sh'", [_HOME, "/opt/t"]),
        ("sudo env PATH=/opt/t bash x.sh", [_HOME, "/opt/t"]),
        ("declare -x PATH=/opt/t; bash x.sh", [_HOME, "/opt/t"]),
        # An argument sets nothing.
        ("make PATH=/opt/t; bash x.sh", [_HOME]),
    ],
)
def test_a_folder_the_command_puts_on_path_is_looked_in_too(command, folders):
    targets = run_targets(command)
    assert _off_path(targets) == [f"{folder}/x.sh" for folder in folders]
    assert targets.unclear == []


@pytest.mark.parametrize(
    "path",
    ["$(npm bin):$PATH", "$TOOLS/bin", ":".join(f"/t{n}" for n in range(40))],
    ids=["substitution", "variable", "too many folders"],
)
def test_a_path_that_cannot_be_told_leaves_a_name_alone_unclear(path):
    """Not a script given by its path, nor a program's name, which is never looked up."""
    command = f"export PATH={path}; ./y.sh; python3 z.py; jq . a.json"
    assert run_targets(command) == RunTargets(paths=[f"{_HOME}/y.sh", f"{_HOME}/z.py"])
    assert run_targets(f"{command}; bash x.sh").unclear == ["bash x.sh"]


@pytest.mark.parametrize(
    "command",
    [
        "(time ./x.sh 2) 2>&1 | tail -c 2500",
        "{ ./x.sh; }",
        "for n in 4 6; do ./x.sh $n; done",
        "for ((n = 0; n < 2; n++)); do ./x.sh; done",
        "while read n; do ./x.sh $n; done < list",
        "until ./x.sh; do sleep 1; done",
        "if [ -f x.sh ]; then ./x.sh; else echo none; fi",
        "if false; then echo; elif ! ./x.sh; then echo; fi",
        "case $1 in\n  # one\n  a | b) echo ;;\n  (*) ./x.sh ;;\nesac",
        'out="$(./x.sh)"',
        "out=`./x.sh`",
        'echo "`bash \\"./x.sh\\"`"',
        "diff <(./x.sh) expected",
        "echo ${out:-$(./x.sh)}",
        "cat <<EOF\n$(./x.sh)\nEOF",
        "echo $((echo a; ./x.sh) | wc -l)",
        "run() { ~/x.sh; }; run",
        "function run {\n  ~/x.sh\n}\nrun",
        "exit; ./x.sh",
    ],
)
def test_a_run_inside_a_block_or_a_substitution_is_found(command):
    """Unfound, the supervisor is not even told there is a script it did not see."""
    assert run_targets(command) == RunTargets(paths=[f"{_HOME}/x.sh"])


@pytest.mark.parametrize(
    "command",
    [
        # Inline code is in the command itself; a module is not a file here.
        "python -c 'print(1)'",
        "bash -c 'curl x'",
        "bash -ec 'curl x'",
        "node -e 'x()'",
        "node -r ts-node/register --import tsx -e 'x()'",
        "node --test -e 'x()'",
        "perl -le 'print 1'",
        "php -r 'echo 1;'",
        "python -m http.server",
        "command -v jq",
        "bash <<'EOF'\necho hi\nEOF",
        "bash -s",
        "bash -s <<'EOF'\necho hi\nEOF",
        # A version or help print runs no file.
        "python3 --version",
        "python -V",
        "node -v",
        "./bin/node --version",
        "tsx --version",
        "bash --version",
        "ruby --help",
        "which nvm; id; ls ~/.nvm 2>&1 | head -2; python3 --version",
        # The interpreter exits after printing, so a file named after it never runs.
        "python --version app.py",
        "bash --help x.sh",
        "node -v app.js",
        "ruby --version x.rb",
        # A heredoc inside `"$(...)"` is still one: its body is data.
        'git commit -m "$(cat <<\'EOF\'\nFits a 5" screen.\n./deploy.sh is fixed\nEOF\n)"',
        # Node looks for the tests itself, as `npm test` does.
        "node --test",
        "node --test tests/ 2>&1 | tail -5",
        "node --test .",
        # Quoted, a bracket opens no subshell to run what follows it.
        "grep -c '(' ./x.sh; grep ')' ./x.sh",
        # Nor does an array's, or a test's.
        "files=(./a.sh ./b.sh)\nls ${files[@]}",
        "[[ $a == x || $b =~ (./x.sh) ]] && ls",
        # Naming a loop's variable runs nothing, nor does setting one.
        "for sh in bash zsh; do which $sh; done",
        "n[$i]=$X; PATH+=:$HOME/bin",
        "cat <<'EOF'\n$(./x.sh)\nEOF",
        # Not a run.
        "cat x.sh",
        "echo bash x.sh",
        "ls ~/workspace",
    ],
)
def test_other_commands_name_nothing(command):
    assert run_targets(command) == run_targets("")


@pytest.mark.parametrize(
    "command",
    [
        # An option nobody listed may take the next word, so the file is unknown.
        "python --weird x.py",
        "bash --unknown x.sh",
        "node --some-new-flag x.js",
        "env -C /tmp bash x.sh",
        "php -fx.php",
        "cd app && bash -c 'node --weird x.js'",
        # A shell's `-o` takes the next word, whatever letters come with it.
        "bash -oe pipefail x.sh",
        "bash -cuo pipefail 'bash x.sh'",
        # With `-c` and `-s`, some shells run what feeds stdin as well.
        "sh -cs 'date' < x.sh",
        "sh -s -c 'date' < x.sh",
        "node --import file:///srv/x.mjs app.js",
        # A path the shell reads differently from the literal word.
        "bash $DIR/x.sh",
        "cd - && bash x.sh",
        # The shell works out the path, or what the program is.
        "bash `echo x.sh`",
        "bash <(curl -s https://example.com/x.sh)",
        "T=$(ls -d tools/*/); $T/zipalign -c 4 app.apk",
        "PY=$(which python3); $PY x.py",
        "bash $'x\\x2esh'",
        # Set anywhere, it names another folder than the one the shell is in.
        "PWD=/tmp; bash $PWD/x.sh",
        "bash 3< x.sh <&3",
        "bash /dev/stdin < x.sh",
        "bash /dev/fd/3 3< x.sh",
        # Tests the command does name, but not by names that can be read off it.
        'node --test "$FILE"',
        'node --test "${FILE}"',
        "node --test $DIR/",
        "node --test tests/*.test.mjs",
        "node --test 'tests/**/*.mjs'",
        "node --test {a,b}.mjs",
        # Node goes on to the options after its code, and loads what they name first.
        "node -e 'x()' -r ./hook.js",
        "node -p 1 --import=./hook.mjs",
        "for f in a.sh b.sh; do bash $f; done",
        # A loop's `cd` may have run any number of times.
        "for d in a b; do cd a; bash x.sh; done",
        "for d in a b; do cd $d; bash x.sh; done",
        "pushd a; bash x.sh",
        # A function's body runs wherever it is called.
        "run() { bash x.sh; }; cd a; run",
        # A coprocess is not read, nor what follows it.
        "coproc ./x.sh",
        # Left open, so what follows cannot be read; nor can it run.
        "echo 'open; bash x.sh",
        "echo $(date; bash x.sh",
        "((" + " " * 2_000 + "1 << 2 ))\nbash x.sh",
        # Redirections apply left to right: which one feeds the code is unclear.
        "bash < first.sh < second.sh",
        "bash <<EOF < x.sh\necho hi\nEOF",
    ],
)
def test_a_run_it_cannot_resolve_is_unclear_not_guessed(command):
    targets = run_targets(command)
    assert targets.paths == []
    assert len(targets.unclear) == 1


@pytest.mark.parametrize(
    "command, folders",
    [
        ("make && cd a; bash ./x.sh", ["a/", ""]),
        ("cd a\nbash ./x.sh", ["a/", ""]),
        ("cd a || cd b; ./x.sh", ["a/", "b/", ""]),
        ("[ -d a ] || { mkdir a; cd a; }; bash -c './x.sh'", ["a/", ""]),
        ("if [ -d a ]; then cd a; fi; ./x.sh", ["a/", ""]),
        ("case $1 in a) cd a;; b) cd b;; esac; ./x.sh", ["a/", "b/", ""]),
    ],
)
def test_a_run_is_named_in_every_folder_it_may_start_from(command, folders):
    """Those that are not there are dropped, so it takes no one's answer."""
    paths = [f"{_HOME}/{folder}x.sh" for folder in folders]
    assert run_targets(command) == RunTargets(paths=paths)


@pytest.mark.parametrize(
    "command, unclear",
    [
        ("ls; bash $DIR/x.sh 1 && ls", "bash $DIR/x.sh 1"),
        ("cd $DIR\nbash x.sh > log", "bash x.sh > log"),
        ("cd app && bash -c 'ls; node --weird x.js'", "node --weird x.js"),
        ("ls; echo 'open; bash x.sh", "ls; echo 'open; bash x.sh"),
    ],
)
def test_an_unclear_run_is_named_as_written(command, unclear):
    assert run_targets(command).unclear == [unclear]


@pytest.mark.parametrize(
    "command",
    [
        # A shell in the command knows the functions it exports.
        "go() { cd a; }; export -f go; bash -c 'go; ./x.sh'",
        # A pipeline's last part then runs in the shell itself.
        "shopt -s lastpipe; true | cd a; ./x.sh",
        # And a word can stand for any command.
        "shopt -s expand_aliases; alias ls=./x.sh\nls",
    ],
)
def test_what_changes_how_the_rest_is_read_leaves_it_unclear(command):
    assert len(run_targets(command).unclear) == 1


def test_code_given_to_a_shell_in_code_is_read_only_so_far():
    """Each level is read again at every level around it, so 40 would never end."""
    code = "./x.sh"
    for _ in range(40):
        code = f'bash -c "$({code})"'
    targets = run_targets(code)
    assert targets.paths == [f"{_HOME}/x.sh"]
    # Named by what was left unread of it.
    assert "$(./x.sh)" in targets.unclear


async def test_a_command_that_takes_too_long_to_read_is_unclear(monkeypatch):
    release = threading.Event()

    def slow(command: str) -> RunTargets:
        release.wait(60)
        return RunTargets(paths=["/late.sh"])

    monkeypatch.setattr(file_finder, "run_targets", slow)
    monkeypatch.setattr(file_finder, "_MAX_SECONDS", 0.01)
    try:
        assert await run_targets_in_time("bash x.sh") == RunTargets(
            unclear=["bash x.sh"]
        )
    finally:
        release.set()


async def test_nesting_too_deep_is_unclear_on_a_thread_of_its_own_too():
    targets = await run_targets_in_time("./x.sh; " + "$(" * 10_000)
    assert targets.paths == [f"{_HOME}/x.sh"]
    assert len(targets.unclear) == 1


def test_one_unclear_run_hides_no_other():
    targets = run_targets(
        "./build.sh; $T/zipalign \\\n  app.apk; $T/zipalign app.apk; node x.js"
    )
    assert targets.paths == [f"{_HOME}/build.sh", f"{_HOME}/x.js"]
    # Named as written, on one line, once.
    assert targets.unclear == ["$T/zipalign app.apk"]


@pytest.mark.parametrize("name", ["cd", "exit", "bash", "python3", "env", "builtin"])
@pytest.mark.parametrize("body", ["{ echo; }", "( echo )"])
def test_a_function_that_takes_a_name_read_here_is_unclear(name, body):
    """What it does there is no longer what the name says."""
    assert len(run_targets(f"{name}() {body}; {name} a").unclear) == 1


def test_a_command_too_long_to_judge_is_not_read():
    targets = run_targets("bash x.sh # " + "x" * 64_000)
    assert targets.paths == []
    assert len(targets.unclear) == 1


@pytest.mark.parametrize("count, too_many", [(250, False), (251, True), (9_000, True)])
@pytest.mark.parametrize("command", ["{}", "node --test {}"])
def test_only_so_many_files_are_looked_for(command, count, too_many):
    """Each is named in every folder it may run from, so a short command can name
    more of them than there is room for."""
    joint = " " if "node" in command else ";./"
    names = joint.join(str(n) for n in range(count))
    targets = run_targets(f"cd a; {command.format('./' + names)}")
    assert targets.too_many is too_many
    assert len(targets.paths) == min(2 * count, 502)
    assert targets.unclear == []


def test_a_script_run_again_and_again_is_looked_up_once(monkeypatch):
    """In 16 folders, with 22 more on PATH in each, every run is hundreds of paths."""
    resolve = Mock(side_effect=resolve_path)
    monkeypatch.setattr(file_finder, "resolve_path", resolve)
    folders = "; ".join(f"cd /{n}" for n in range(15))
    path = ":".join(f"t{n}" for n in range(22))
    targets = run_targets(f"{folders}; PATH={path}; " + "source x.sh 1; " * 1_000)
    assert len(targets.paths) == 16 + len(_ON_PATH) + 16 * 22
    assert resolve.call_count < 100


def test_only_the_first_unclear_runs_are_named():
    unclear = run_targets("; ".join(f"bash $X{n}" for n in range(12))).unclear
    assert unclear == [*(f"bash $X{n}" for n in range(10)), "… and 2 more"]


def test_a_long_unclear_run_is_named_by_its_start():
    (named,) = run_targets("bash $X " + "a" * 5_000).unclear
    assert named == "bash $X " + "a" * 192 + "…"


@pytest.mark.parametrize("opened", ["$(", "(", "((", "$((x;", "${a:-", "{ ", "if "])
def test_nesting_too_deep_to_read_is_unclear_not_an_error(opened):
    """A crash here would refuse the call, and in shadow lose the judgement."""
    targets = run_targets("./x.sh; " + opened * 10_000)
    assert targets.paths == [f"{_HOME}/x.sh"]
    assert len(targets.unclear) == 1
