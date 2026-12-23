"""The files a shell command runs, which the supervisor reads with the command."""

import threading

import pytest

from backend.copilot.gate import executed_files
from backend.copilot.gate.executed_files import (
    RunTargets,
    run_targets,
    run_targets_in_time,
)

_HOME = "/home/user"
_W = f"{_HOME}/workspace"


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
    assert run_targets(command).paths == paths
    assert run_targets(command).unclear == []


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
        'echo "`bash \\"x.sh\\"`"',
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
        # Node picks the tests, as `npm test` does.
        "node --test",
        "node --test tests/ 2>&1 | tail -5",
        "node --test 'tests/*.test.mjs'",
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
        'node --test "$FILE"',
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
        ("make && cd a; bash x.sh", ["a/", ""]),
        ("cd a\nbash x.sh", ["a/", ""]),
        ("cd a || cd b; ./x.sh", ["a/", "b/", ""]),
        ("[ -d a ] || { mkdir a; cd a; }; bash -c './x.sh'", ["a/", ""]),
        ("if [ -d a ]; then cd a; fi; bash x.sh", ["a/", ""]),
        ("case $1 in a) cd a;; b) cd b;; esac; bash x.sh", ["a/", "b/", ""]),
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


def test_code_given_to_a_shell_in_code_is_read_only_so_far():
    """Each level is read again at every level around it, so 40 would never end."""
    code = "bash x.sh"
    for _ in range(40):
        code = f'bash -c "$({code})"'
    targets = run_targets(code)
    assert targets.paths == [f"{_HOME}/x.sh"]
    assert len(targets.unclear) > 1


async def test_a_command_that_takes_too_long_to_read_is_unclear(monkeypatch):
    release = threading.Event()

    def slow(command: str) -> RunTargets:
        release.wait(60)
        return RunTargets(paths=["/late.sh"])

    monkeypatch.setattr(executed_files, "run_targets", slow)
    monkeypatch.setattr(executed_files, "_MAX_SECONDS", 0.01)
    try:
        assert await run_targets_in_time("bash x.sh") == RunTargets(
            unclear=["bash x.sh"]
        )
    finally:
        release.set()


def test_one_unclear_run_hides_no_other():
    targets = run_targets(
        "bash build.sh; $T/zipalign \\\n  app.apk; $T/zipalign app.apk; node x.js"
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


def test_only_the_first_unclear_runs_are_named():
    unclear = run_targets("; ".join(f"bash $X{n}" for n in range(12))).unclear
    assert unclear == [*(f"bash $X{n}" for n in range(10)), "… and 2 more"]


def test_a_long_unclear_run_is_named_by_its_start():
    (named,) = run_targets("bash $X " + "a" * 5_000).unclear
    assert named == "bash $X " + "a" * 192 + "…"


@pytest.mark.parametrize("opened", ["$(", "(", "((", "$((x;", "${a:-", "{ ", "if "])
def test_nesting_too_deep_to_read_is_unclear_not_an_error(opened):
    """A crash here would refuse the call, and in shadow lose the judgement."""
    targets = run_targets("bash x.sh; " + opened * 10_000)
    assert targets.paths == [f"{_HOME}/x.sh"]
    assert len(targets.unclear) == 1
