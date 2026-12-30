"""The files a shell command runs, which the supervisor reads with the command."""

import posixpath
import threading
from unittest.mock import Mock

import pytest

from backend.copilot.gate import file_finder
from backend.copilot.gate.file_finder import (
    RunTargets,
    Target,
    run_targets,
    run_targets_in_time,
)
from backend.copilot.gate.shell_commands import Shell, resolve_path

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
        ("set -eu; shopt -s globstar; ./x.sh", [f"{_HOME}/x.sh"]),
        ("grep -o physical lastpipe; ./x.sh", [f"{_HOME}/x.sh"]),
        ("npm config set $X; alias; ./x.sh", [f"{_HOME}/x.sh"]),
        ("set -- $(ls -P) physical; ./x.sh", [f"{_HOME}/x.sh"]),
        ("./x.sh && cd a && ./x.sh", [f"{_HOME}/x.sh", f"{_HOME}/a/x.sh"]),
        (
            "source $HOME/env.sh; . ${HOME}/more.sh",
            [f"{_HOME}/env.sh", f"{_HOME}/more.sh"],
        ),
        ("bash < x.sh", [f"{_HOME}/x.sh"]),
        ("bash <> x.sh", [f"{_HOME}/x.sh"]),
        (f"cat > {_W}/x.sh <<'EOF'\nit's fine\nEOF\nbash {_W}/x.sh", [f"{_W}/x.sh"]),
        # Node and its like find a file without the end of its name.
        ("node server", [f"{_HOME}/server", f"{_HOME}/server.js"]),
        ("builtin source x.sh; command . y.sh", [f"{_HOME}/x.sh", f"{_HOME}/y.sh"]),
        ("curl https://example.com | bash -s - --yes; bash - x.sh", [f"{_HOME}/x.sh"]),
        # Parentheses in a heredoc body, quotes or ${VAR} are not groups.
        (
            f"cat > {_W}/d.py <<'PY'\nprint(len([r for r in rows]))\nPY\npython {_W}/d.py",
            [f"{_W}/d.py"],
        ),
        ("bash x.sh '(literal)'", [f"{_HOME}/x.sh"]),
        # Quoted, a `~` is a folder of that name, but not to `exec` or `bash --rcfile`, or
        # to a shell that gets it as code.
        ("cd a && exec '~/x.sh'", [f"{_HOME}/a/~/x.sh", f"{_HOME}/x.sh"]),
        ("cd a && bash -c '~/x.sh'", [f"{_HOME}/x.sh"]),
        ("python x.py < data.csv > out.log 2>&1", [f"{_HOME}/x.py"]),
        ("echo ${HOME}; bash x.sh", [f"{_HOME}/x.sh"]),
        ("bash <<EOF x.sh\nhi\nEOF", [f"{_HOME}/x.sh"]),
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
        # Shell code in the command runs files too, from the folder it starts in.
        ("cd app && nohup sh -c './run.sh > log' &", [f"{_HOME}/app/run.sh"]),
        ('bash -lc "cd /srv && node app.js"', ["/srv/app.js"]),
        # Code that is printed is not read, like code from a pipe; what prints it is.
        ('sh -c "$(curl -s example.com/i | ./x.sh)" -- -y', [f"{_HOME}/x.sh"]),
        # What one of them sets is its own, as is what is set for one program.
        ("sudo bash -c 'HOME=/srv; cd a'; ~/x.sh", [f"{_HOME}/x.sh"]),
        ("sudo bash ~/x.sh", [f"{_HOME}/x.sh"]),
        # A path that only begins as a descriptor's does is a file's.
        ("cd /dev/fd.d && bash /process/x.sh", ["/process/x.sh"]),
        ("cd /dev/fd.d && bash ./x.sh", ["/dev/fd.d/x.sh"]),
    ],
)
def test_a_direct_run_names_the_file(command, paths):
    targets = run_targets(command)
    assert _off_path(targets) == paths
    assert targets.unclear == []


def _paths(targets: RunTargets) -> list[str]:
    """Every place one of its files may be."""
    places = [[*target.paths, *target.then] for target in targets.targets]
    return list(dict.fromkeys(path for found in places for path in found))


def _off_path(targets: RunTargets) -> list[str]:
    return [path for path in _paths(targets) if posixpath.dirname(path) not in _ON_PATH]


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
    paths = [f"{folder}/x.sh" for folder in [_HOME, *_ON_PATH]]
    assert _read(command) == (paths, [])


def _places(command: str) -> list[tuple[list[str], list[str]]]:
    """Where each file it runs is looked for first, and then."""
    return [(target.paths, target.then) for target in run_targets(command).targets]


def _read(command: str) -> tuple[list[str], list[str]]:
    """Every place a file it runs may be, and the runs that are unclear."""
    targets = run_targets(command)
    assert not targets.too_many
    return _paths(targets), targets.unclear


@pytest.mark.parametrize(
    "command, folders",
    [
        ("bash x.sh", [_HOME]),
        ("sh -e x.sh 1", [_HOME]),
        ("cd a; sudo bash x.sh", [f"{_HOME}/a", _HOME]),
    ],
)
def test_a_shell_looks_on_path_only_for_a_script_that_is_not_in_its_folder(
    command, folders
):
    """So those places are read only then, and a failed read of one holds no call
    whose script is where it was looked for first."""
    (target,) = run_targets(command).targets
    assert target.paths == [f"{folder}/x.sh" for folder in folders]
    assert target.then == [f"{folder}/x.sh" for folder in _ON_PATH]


@pytest.mark.parametrize("command", ["source x.sh", "builtin . x.sh 1"])
def test_source_looks_on_path_before_its_own_folder(command):
    """So the one on PATH is never left unread for the one beside it."""
    (target,) = run_targets(command).targets
    assert target.paths == [f"{folder}/x.sh" for folder in [_HOME, *_ON_PATH]]
    assert target.then == []


def test_a_script_given_to_both_is_looked_for_as_each_does():
    by_bash, by_source = run_targets("bash x.sh; source x.sh").targets
    assert by_bash.then and not by_source.then
    assert set(by_source.paths) == {*by_bash.paths, *by_bash.then}
    by_python, by_bash = run_targets("python3 x.sh; bash x.sh").targets
    assert by_bash.then and not by_python.then
    as_stdin, by_name = run_targets("bash < x.sh; bash x.sh").targets
    assert by_name.then and not as_stdin.then
    both = run_targets("node package.json; npm test")
    (by_node,), (by_npm,) = both.targets, both.packages
    assert by_npm.then and not by_node.then


def test_a_file_run_in_two_ways_is_read_on_as_each_takes_it():
    by_python, by_itself = run_targets("python3 ./x.sh; ./x.sh").targets
    assert by_python.follow is None
    assert by_itself.follow is not None and by_itself.follow.kind == "program"
    build, test = run_targets("npm run build; npm test").packages
    assert build.follow is not None and test.follow is not None
    assert "build" in build.follow.scripts and "test" in test.follow.scripts


def test_only_the_script_given_by_its_name_alone_is_looked_for_on_path():
    assert _places("bash --rcfile rc x.sh") == [
        ([f"{_HOME}/rc"], []),
        ([f"{_HOME}/x.sh"], [f"{folder}/x.sh" for folder in _ON_PATH]),
    ]


@pytest.mark.parametrize(
    "command",
    ["source ./x.sh", "bash ~/x.sh", "bash < x.sh", "python3 x.sh", "node x.sh"],
)
def test_nothing_else_is_looked_for_on_path(command):
    assert _places(command) == [([f"{_HOME}/x.sh"], [])]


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
        # What is set before a function is set in it.
        ("f() { cd /srv && . x.sh; }; PATH=/opt/t f", ["/srv", "/opt/t"]),
        # An argument sets nothing, nor does what is set for another program.
        ("make PATH=/opt/t; bash x.sh", [_HOME]),
        ("PATH=$(npm bin):$PATH tsc; bash x.sh", [_HOME]),
        ("bash -c 'PATH=$X'; bash x.sh", [_HOME]),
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
    assert _read(command) == ([f"{_HOME}/y.sh", f"{_HOME}/z.py"], [])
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
        "case $1 in (a)./x.sh;; esac",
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
        # What is stuck to an array is part of it, a `#` or a quoted `;` included.
        "n=(4 6)#; ./x.sh",
        "n=(4 6)\\; ./x.sh",
    ],
)
def test_a_run_inside_a_block_or_a_substitution_is_found(command):
    """Unfound, the supervisor is not even told there is a script it did not see."""
    assert _read(command) == ([f"{_HOME}/x.sh"], [])


@pytest.mark.parametrize(
    "command, paths",
    [
        # What follows `xargs` is a command, and the items it reads are its last words.
        ("ls | xargs -n1 -P 4 ./x.sh --fast", [f"{_HOME}/x.sh"]),
        ("ls | xargs -0r python3 x.py", [f"{_HOME}/x.py"]),
        ("ls | sudo xargs --max-args=1 sh -c 'cd a && ./x.sh' _", [f"{_HOME}/a/x.sh"]),
        ("ls | xargs timeout -k 1 5 ./x.sh", [f"{_HOME}/x.sh"]),
        # Its words are the shell's own, under sudo too: this is no home of root's.
        ("ls | sudo xargs ~/x.sh", [f"{_HOME}/x.sh"]),
        (
            "sudo find ~/a -exec ~/x.sh {} + -execdir ~/y.sh \\;",
            [f"{_HOME}/x.sh", f"{_HOME}/y.sh"],
        ),
        # With a mark for them, they stand where it is.
        ("ls | xargs -I{} sh -c 'echo {}; ./x.sh'", [f"{_HOME}/x.sh"]),
        ("ls | xargs -I % ./x.sh --name %", [f"{_HOME}/x.sh"]),
        # Reading the items from a file, it leaves its command the stdin it has.
        ("xargs -a list bash -s -- < x.sh", [f"{_HOME}/x.sh"]),
        ("xargs --arg-file=list node - < x.js", [f"{_HOME}/x.js"]),
        # So is each `-exec` of `find`, up to its `;`, or a `+` that follows a `{}`.
        ("find . -name '*.py' -exec ./x.sh {} +", [f"{_HOME}/x.sh"]),
        (
            "find . -exec ./x.sh {} \\; -o -exec python3 y.py a{} + -ok ./z.sh ';'",
            [f"{_HOME}/x.sh", f"{_HOME}/y.py", f"{_HOME}/z.sh"],
        ),
        ("find . -exec echo + \\; -exec ./x.sh \\;", [f"{_HOME}/x.sh"]),
        ("find . -ok ./x.sh {} + ./y.sh \\;", [f"{_HOME}/x.sh"]),
        (
            "cd a && find . -exec sh -c './x.sh \"$1\"' _ {} \\;",
            [f"{_HOME}/a/x.sh"],
        ),
        ("find . -exec bash < x.sh \\;", [f"{_HOME}/x.sh"]),
        # An `-execdir` runs in the folder of each file, which a path from `/` is not in.
        ("find . -execdir /opt/x.sh {} \\;", ["/opt/x.sh"]),
        # The code `eval` is given is the shell's own, its words joined.
        ("eval './x.sh a'", [f"{_HOME}/x.sh"]),
        ("eval ./x.sh '&&' bash ./y.sh", [f"{_HOME}/x.sh", f"{_HOME}/y.sh"]),
        ("cd a && builtin eval -- '(./x.sh)'", [f"{_HOME}/a/x.sh"]),
        ("eval 'A=1 ./x.sh'; ./y.sh", [f"{_HOME}/x.sh", f"{_HOME}/y.sh"]),
        (
            "eval 'HOMES=1 PATHS=2'; ./x.sh; bash ~/y.sh",
            [f"{_HOME}/x.sh", f"{_HOME}/y.sh"],
        ),
        ("ls | xargs sh -c 'eval \"./x.sh\"' _", [f"{_HOME}/x.sh"]),
    ],
)
def test_a_command_or_code_a_program_is_given_is_read_too(command, paths):
    assert _read(command) == (paths, [])


@pytest.mark.parametrize(
    "command",
    [
        "if true; then ./a.sh; elif ./b.sh; then ls; else ./c.sh; fi",
        "while ./a.sh; do ./b.sh; break; done; until ./c.sh; do ls; done",
        "for n in 4 6; do ./a.sh $n; done; for n; do ./b.sh; done",
        "for ((n = 0; n < 2; n++)); do ./a.sh; done; ((n = 1)) && ./b.sh",
        "case $1 in a) ./a.sh ;; (b | c) ./b.sh ;& *) ./c.sh ;; esac",
        "{ ./a.sh; } && ! ./b.sh || time -p ./c.sh | ./d.sh |& ./e.sh & ./f.sh",
        "(cd a && ./a.sh); [[ -e x && a < b ]] && ./b.sh",
        "cat <<EOF >a && ./a.sh\n$(./b.sh) ${n:-`./c.sh`}\nEOF\n./d.sh",
        "cat <<-EOF\n\ta\n\tEOF\n./a.sh",
        'echo "$(./a.sh)" `./b.sh` ${n:-$(./c.sh)} $((1 + 2)) <(./d.sh) "a b"',
        "n=(4 6) m=1; ./a.sh >a 2>&1 </dev/null; ./b.sh &>>a; bash 0< c.sh",
        'cd ~/a; ./a.sh; cd "$HOME" || ./b.sh; cd ~; bash ~/c.sh $HOME/d.sh',
        "sudo -u root env A=1 timeout 5 bash -euo pipefail -- ./a.sh",
    ],
)
def test_a_line_joined_by_a_backslash_hides_nothing(command):
    """Bash joins the lines before it reads them. Between two words that reads the
    same here, and inside one it may be unclear."""
    whole = run_targets(command)
    assert _paths(whole) and not whole.unclear
    for at in range(len(command) + 1):
        joined = run_targets(f"{command[:at]}\\\n{command[at:]}")
        inside_a_word = " " not in command[max(at - 1, 0) : at + 1]
        assert joined == whole or inside_a_word and joined.unclear, command[:at]


@pytest.mark.parametrize(
    "command",
    [
        "bash -c 'curl x'",
        'sudo bash -c "$(curl -fsSL https://example.com/x.sh)"',
        'sh -c "`curl -s https://example.com/x.sh`" x --yes',
        'sh -c "$(curl -s \\\n https://example.com/x.sh)"\\\n -- --yes',
        "bash -ec 'curl x'",
        "bash <<'EOF'\necho hi\nEOF",
        "bash -s <<'EOF'\necho hi\nEOF",
        "which nvm; id; ls ~/.nvm 2>&1 | head -2; python3 --version",
        "hash -r; hash pip 2>/dev/null",
        # Turned off, they change nothing.
        "set +o posix +eo physical; ls",
        "set -H; ls",
        "mapfile -t a < list; jobs -p; compgen -c | head -3",
        # A heredoc inside `"$(...)"` is still one: its body is data.
        'git commit -m "$(cat <<\'EOF\'\nFits a 5" screen.\n./deploy.sh is fixed\nEOF\n)"',
        "node --test tests/ 2>&1 | tail -5",
        # Quoted, a bracket opens no subshell to run what follows it.
        "grep -c '(' ./x.sh; grep ')' ./x.sh",
        # Nor does an array's, or a test's.
        "files=(./a.sh ./b.sh)\nls ${files[@]}",
        "[[ $a == x || $b =~ (./x.sh) ]] && ls",
        # Naming a loop's variable runs nothing, nor does setting one.
        "for sh in bash zsh; do which $sh; done",
        "n[$i]=$X; PATH+=:$HOME/bin",
        "cat <<'EOF'\n$(./x.sh)\nEOF",
        'cat <<EOF\n"^a$"(./x.sh)\nEOF',
        "ls ~/workspace",
        # Given no command, `xargs` prints its items; given one, it gives that no stdin.
        "ls | xargs",
        "ls | xargs -0 -n 1",
        "ls | xargs wc -l",
        "ls | xargs python3 -c 'x()'",
        "ls | xargs bash -s -- < x.sh",
        "ls | xargs node - < x.js",
        "ls | xargs --version bash x.sh",
        # Checking the syntax of files runs none of them.
        "node --check src/*.js test/*.js",
        "ls | xargs -n1 node --check",
        "ls | xargs -n1 bash -n",
        "ls | xargs -I{} php -l {}",
        "xargs -a names -n1 bash -n",
        'find "$X" -exec php -l {} \\;',
        "find . -execdir sh -n {} \\;",
        "find . -exec perl -pi -e 's/a/b/' {} +",
        # What is done to the files is in the code. One at a time is taken for no option,
        # and Perl has none that runs a file.
        "ls | xargs -n1 node -e 'x()'",
        "ls | xargs perl -pi -e 's/a/b/'",
        "ls | xargs -n1 perl -ne print",
        "find . -name '*.sh' -exec wc -l {} +",
        "find . -name x.sh -delete",
        "find . -exec \\;",
        # Printed by a substitution, code is not here to read, like code from a pipe.
        'eval "$(ssh-agent -s)"',
        'eval export "$(printenv A)"',
        "eval echo $VAR",
        "eval",
        "eval --",
        # Given no command, npm runs no script; `npx` runs none of the package's own.
        "npm -v",
        "npm --help",
        "npx tsc --noEmit",
        # Told of another package, or in a folder the shell works out, npm has none that
        # can be named: such a command is judged by itself, as one of `make` is.
        "npm run build -w app",
        "npm -ws test",
        "npm --prefix $DIR run build",
        'cd "$DIR" && npm ci',
        "for d in a b; do (cd $d && npm test); done",
        "find . -name package.json -execdir npm install \\;",
        # Nor where a setting in front of it may name another, or the shell for it.
        "npm_config_workspace=a npm test",
        "env NPM_CONFIG_SCRIPT_SHELL=./x.sh npm run build",
        "export npm_config_prefix=/srv/other; npm test",
        "cd app && export A=1 NPM_config_workspace=b && npm run build",
        "npm_config_script_shell=./x.sh bash -c 'npm test'",
        "npm_config_workspace=a xargs -n1 npm test --",
        "npm_config_workspace=a find . -name '*.x' -exec npm test \\;",
        "HOME=/srv; cd; npm test",
    ],
)
def test_other_commands_name_nothing(command):
    assert run_targets(command) == run_targets("")


@pytest.mark.parametrize(
    "command",
    [
        "cd app && bash -c 'node --weird x.js'",
        # A path the shell reads differently from the literal word.
        "bash $DIR/x.sh",
        "bash '$HOME/x.sh'",
        "cd - && bash x.sh",
        # A pattern with groups, one of which starts it.
        "shopt -s extglob\nbash ./x@(1|2).sh",
        "shopt -s extglob\n!(q)/x.sh",
        "bash -O extglob -c '!(echo)'",
        # Builtins that run a command they are given.
        "jobs -x ./x.sh 1",
        "compgen -C ./x.sh a",
        "mapfile -tC ./x.sh -c 1 < list",
        "readarray -C ./x.sh < list",
        'compgen "$option" ./x.sh',
        # Root's home folder is another, as may be one the command sets.
        "sudo bash -c 'cd && ./x.sh'",
        "HOME=/srv; bash ~/x.sh",
        "HOME[0]=/srv; cd; bash x.sh",
        "HOME=/srv sh -c '$HOME/x.sh'",
        "CDPATH=/srv bash -c 'cd a && ./x.sh'",
        # As it is in a function it is set before.
        "f() { bash ~/x.sh; }; HOME=/srv f",
        # An option that takes it to another folder, before a variable it sets.
        "env -C /tmp PATH=/opt/t bash x.sh",
        # The shell in it starts with a PATH that cannot be told.
        "PATH=$X bash -c 'source x.sh'",
        "read PATH < list; source x.sh",
        "export {PATH,X}=/opt/t; source x.sh",
        "for PATH in a b; do source x.sh; done",
        # The shell works out the path, or what the program is.
        "bash `echo x.sh`",
        "bash <(curl -s https://example.com/x.sh)",
        "T=$(ls -d tools/*/); $T/zipalign -c 4 app.apk",
        "PY=$(which python3); $PY x.py",
        'bash -c "$CODE"',
        "$(echo ./x.sh)",
        "env $(echo ./x.sh a=b) c",
        "env `echo ./x.sh a=b` c",
        "env {a=1,./x.sh} c",
        # So does a shell started here, unless this one prints all of its code for it.
        "bash -c '$(echo ./x.sh)'",
        'bash -c "$(echo bash) ./x.sh"',
        'bash -c "$(echo .)/x.sh"',
        "{bash,x.sh}",
        "b?sh x.sh",
        "bash $'x\\x2esh'",
        # Set anywhere, it names another folder than the one the shell is in.
        "PWD=/tmp; bash $PWD/x.sh",
        "bash 3< x.sh <&3",
        "bash 3< x.sh 0>&3",
        "bash /dev/stdin < x.sh",
        "bash /dev/fd/3 3< x.sh",
        # Nor by another way to write such a path.
        "bash //dev/stdin < x.sh",
        "bash ../../dev/./fd/3 3< x.sh",
        "cd /dev; bash stdin < x.sh",
        "cd /proc && bash self/fd/0 < x.sh",
        # What a substitution runs is no heredoc's body.
        "cat <<EOF; echo $(\n./x.sh\nEOF\n)\nhello\nEOF",
        # Tests the command does name, but not by names that can be read off it.
        'node --test "$FILE"',
        'node --test "${FILE}"',
        "node --test $DIR/",
        "node --test tests/*.test.mjs",
        "node --test 'tests/**/*.mjs'",
        "node --test {a,b}.mjs",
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
        # In `a`, or not, by the version of bash.
        "echo $(cat <<EOF)\ncd a || exit\nEOF\nbash ./x.sh",
        # In a heredoc's `${…}` the quotes go first, and leave a `$(…)`.
        'cat <<EOF\n${x:-$""(./x.sh)}\nEOF',
        'cat <<EOF\n${x:-"$"(./x.sh)}\nEOF',
        'cat <<EOF\n${x:-$"\\\n"(./x.sh)}\nEOF',
        "((" + " " * 2_000 + "1 << 2 ))\nbash x.sh",
        # An item `xargs` reads is the script, the code, an option with what that takes,
        # an option's value or the program.
        "ls | xargs bash",
        "ls | xargs bash -s",
        "ls | xargs tsx watch",
        "ls | xargs -n1 node",
        "ls | xargs node -e 'x()'",
        "ls | xargs node -i -e 'x()'",
        "ls | xargs node --check",
        "ls | xargs php -l",
        "ls | xargs bash -n",
        "ls | xargs bash -nu",
        "ls | xargs bash -nc",
        "ls | xargs -n1 bash -n +o noexec",
        # Reading its items from a file, it gives the command its own stdin.
        "xargs -a names -n1 bash -n < x.sh",
        "xargs -a names -I{} bash -n {} < x.sh",
        # So is one item, where the code or the script should be.
        "ls | xargs -n1 bash",
        "ls | xargs -n1 bash -c",
        "ls | xargs -n1 python3 -c",
        "ls | xargs -n1 node -e",
        "ls | xargs -n1 node -r",
        "ls | xargs -I % python3 -m %",
        "ls | xargs -I % node -r % x.js",
        "ls | xargs -n1 bash --rcfile",
        # A file to check may be an option: `+n` turns the check off again, and one like
        # `--require=./x.js` has a file run that Node loads first.
        "bash -n *",
        "bash -n $X x.sh",
        'bash -n "$X" < x.sh',
        "bash -n {+n,x.sh}",
        'node --check "$X"',
        "node --check `f`",
        "php -l *.php",
        'for f in *.sh; do bash -n "$f"; done',
        'ls | xargs -I{} bash -n "$X" {}',
        # Where the file to check comes out as nothing, the next word may be an option.
        "bash -n $X +o noexec ./x.sh",
        "node --check `f` -r ./hook.js x.js",
        "ls | xargs node --test",
        "ls | xargs bash -c",
        "ls | xargs python3 -c",
        "ls | xargs python3 -m",
        "ls | xargs bash -o",
        "ls | xargs python3 -W",
        "ls | xargs env",
        "ls | xargs sudo -u",
        "ls | xargs nice -n",
        "ls | xargs timeout",
        "ls | xargs timeout 5",
        "ls | xargs xargs",
        # So it is where the mark stands, whatever the mark.
        "ls | xargs -I{} bash {}",
        "ls | xargs -I % bash %",
        "ls | xargs -i bash {}",
        "ls | xargs --replace bash {}",
        "ls | xargs --replace=@ ./@.sh",
        "ls | xargs -I % sh -c 'bash %'",
        # Told to take them by lines after that, it has no mark, and they come last.
        "ls | xargs -I % -L 1 nohup",
        "ls | xargs --replace -n 2 bash",
        # It may be an `-exec` of its own.
        "ls | xargs find . -name",
        "ls | xargs --weird ./x.sh",
        "ls | xargs -n1 -i{} ./x.sh",
        # The file `find` found is the script, or the program. Of several, one may be an
        # option.
        "find . -exec bash -n {} +",
        "find . -execdir node -e 'x()' {} +",
        "find . -name '*.sh' -exec bash {} \\;",
        "find . -exec {} \\;",
        "find . -exec node -e {} \\;",
        "find . -exec python3 -c {} +",
        "find . -exec ./{} +",
        "find . -exec sh -c 'bash {}' \\;",
        # In the folder of each file, which cannot be told.
        "find . -execdir ./x.sh {} \\;",
        "find . -okdir bash x.sh \\;",
        "find . -execdir sh -c ./x.sh \\;",
        # A shell that sudo starts through one of them has root's home.
        "ls | sudo xargs sh -c 'cd && ./x.sh'",
        "sudo find . -exec sh -c '~/x.sh' \\;",
        "sudo find . -execdir sh -c '~/x.sh' \\;",
        # The shell works out the code, or a part of it that is a program.
        'eval "$CMD"',
        "eval bash $DIR/x.sh",
        "eval 'bash $DIR/x.sh'",
    ],
)
def test_a_run_it_cannot_resolve_is_unclear_not_guessed(command):
    targets = run_targets(command)
    assert _paths(targets) == []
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
    assert _read(command) == (paths, [])


@pytest.mark.parametrize(
    "command, unclear",
    [
        ("ls; bash $DIR/x.sh 1 && ls", "bash $DIR/x.sh 1"),
        ("cd $DIR\nbash x.sh > log", "bash x.sh > log"),
        ("cd app && bash -c 'ls; node --weird x.js'", "node --weird x.js"),
        ("cd - && bash x.sh", "bash x.sh"),
        ("ls; pushd a; bash x.sh 1", "bash x.sh 1"),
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
        # A `cd l/..` then goes to the folder that holds what `l` links to.
        "set -eP; cd l/..; ./x.sh",
        "set -o physical; cd l/..; ./x.sh",
        # Any word may be an alias where one is made, which `sh` always follows.
        "alias ls=./x.sh\nls",
        "sh -c 'alias ls=./x.sh\nls'",
        'alias "$as"; ls',
        # Or be given the file it runs.
        "hash -p ./x.sh ls; ls",
        "hash -rp./x.sh ls; ls",
        "BASH_CMDS[ls]=./x.sh; ls",
        "BASH_CMDS+=([ls]=./x.sh); ls",
        "set -o posix; PATH=/srv true; ls",
        "set -k; ls PATH=/srv",
        "POSIXLY_CORRECT=1 bash -c ls",
        # `!(echo)` then stands for the names of the other files: `bash x.sh`, perhaps.
        "shopt -s extglob\n!(echo)",
        # An earlier command can run again, here in `a`.
        "set -o history -H\n./x.sh\ncd a\n!./x",
        "shopt -so history; ls",
        "history -s ./x.sh; fc -s ./x",
        # Such an option may be spelled in another way.
        "shopt -so physical; cd l/..; ./x.sh",
        # The `-u` comes too late: `lastpipe` is on by then.
        "shopt -s lastpipe -u; true | cd a; ./x.sh",
        "shopt -s -o posix; PATH=/srv true; ls",
        "set $o; cd l/..; ./x.sh",
        "shopt -s $o; true | cd a; ./x.sh",
        "shopt -s last{pipe,}; true | cd a; ./x.sh",
        "env BASHOPTS=lastpipe bash -c 'true | cd a; ./x.sh'",
    ],
)
def test_what_changes_how_the_rest_is_read_leaves_it_unclear(command):
    assert len(run_targets(command).unclear) == 1


def test_code_given_to_a_shell_in_code_is_read_only_so_far():
    """Each level is read again at every level around it, so 40 would never end."""
    code = "./x.sh"
    for _ in range(40):
        code = f'bash -c "echo $({code})"'
    targets = run_targets(code)
    assert _paths(targets) == [f"{_HOME}/x.sh"]
    # Named by what was left unread of it.
    assert "echo $(./x.sh)" in targets.unclear


async def test_a_command_that_takes_too_long_to_read_is_unclear(monkeypatch):
    release = threading.Event()

    def slow(command: str, shell: Shell | None) -> RunTargets:
        release.wait(60)
        return RunTargets(targets=[Target(paths=["/late.sh"])])

    monkeypatch.setattr(file_finder, "run_targets", slow)
    monkeypatch.setattr(file_finder, "_MAX_SECONDS", 0.01)
    try:
        assert await run_targets_in_time("bash x.sh") == RunTargets(
            unclear=["bash x.sh"]
        )
    finally:
        release.set()


def test_the_same_word_is_looked_up_again_with_another_home():
    targets = _read("~/x.sh; sudo bash -c '~/x.sh'")
    assert targets == ([f"{_HOME}/x.sh"], ["~/x.sh"])


async def test_nesting_too_deep_is_unclear_on_a_thread_of_its_own_too():
    targets = await run_targets_in_time("./x.sh; " + "$(" * 10_000)
    assert _paths(targets) == [f"{_HOME}/x.sh"]
    assert len(targets.unclear) == 1


def test_one_unclear_run_hides_no_other():
    targets = run_targets(
        "./build.sh; $T/zipalign \\\n  app.apk; $T/zipalign app.apk; node x.js"
    )
    assert _paths(targets) == [f"{_HOME}/build.sh", f"{_HOME}/x.js"]
    # Named as written, on one line, once.
    assert targets.unclear == ["$T/zipalign app.apk"]


@pytest.mark.parametrize(
    "command, folders",
    [
        ("npm run build", [_HOME]),
        ("cd app && npm test -- --watch", [f"{_HOME}/app"]),
        ("cd app; sudo npm i", [f"{_HOME}/app", _HOME]),
        ("ls | xargs -n1 npm run build --", [_HOME]),
        ("cat list | xargs npm install", [_HOME]),
        ("for s in lint test; do npm run $s; done", [_HOME]),
    ],
)
def test_npm_runs_the_scripts_of_the_package_it_is_in_or_the_nearest_above(
    command, folders
):
    """So its `package.json` is read where npm looks for it: above only if it is
    missing."""
    targets = run_targets(command)
    for package, folder in zip(targets.packages, folders, strict=True):
        assert package.paths == [f"{folder}/package.json"]
        up = [f"{folder}{'/..' * n}/package.json" for n in (1, 2, 3)]
        assert package.then == up[: folder.count("/")]
        assert package.nearest
    # It is no file the call must be shown with.
    assert targets.targets == targets.unclear == []


@pytest.mark.parametrize(
    "command, paths, packages",
    [
        ("~/node/bin/npm run build", [f"{_HOME}/node/bin/npm"], 1),
        ("ls | ./xargs ./x.sh", [f"{_HOME}/xargs", f"{_HOME}/x.sh"], 0),
        ("/opt/find . -exec ./x.sh \\;", ["/opt/find", f"{_HOME}/x.sh"], 0),
        # Not one that comes with the system.
        ("/usr/bin/npm run build", [], 1),
        (
            "ls | /usr/bin/xargs -I{} /bin/find {} -exec ./x.sh \\;",
            [f"{_HOME}/x.sh"],
            0,
        ),
    ],
)
def test_such_a_program_given_by_its_path_is_a_file_that_runs_too(
    command, paths, packages
):
    """And each is read on, like any program, if a shell runs it."""
    targets = run_targets(command)
    assert [target.paths[0] for target in targets.targets] == paths
    assert {t.follow.kind for t in targets.targets if t.follow} <= {"program"}
    assert all(target.follow for target in targets.targets)
    assert targets.unclear == []
    assert len(targets.packages) == packages


def test_only_so_many_places_are_looked_in_for_packages():
    """They hold no call, so the rest are left out. A short command can name thousands,
    each as long as its folder is deep."""
    runs = [f"cd /a/b/c/d/e/f/{n} && npm test" for n in range(70)]
    targets = run_targets("; ".join(runs))
    places = [path for each in targets.packages for path in each.paths + each.then]
    assert 490 < len(places) <= 500
    assert not targets.too_many
    deep = run_targets(f"cd {'/a' * 1_500} && npm test")
    assert deep.packages == [] and not deep.too_many


def test_a_package_is_looked_up_once_for_each_of_its_scripts():
    assert len(run_targets("npm test; npm run lint; " * 500).packages) == 2


def test_no_folder_is_above_the_first():
    assert _package_places("cd / && npm test") == (["/package.json"], [])


def _package_places(command: str) -> tuple[list[str], list[str]]:
    (package,) = run_targets(command).packages
    return package.paths, package.then


@pytest.mark.parametrize(
    "command, path",
    [
        ("npm --prefix app run build", f"{_HOME}/app/package.json"),
        ("cd app && npm test -C=../other", f"{_HOME}/app/../other/package.json"),
        ("npm -C ~/app i", f"{_HOME}/app/package.json"),
    ],
)
def test_npm_told_the_folder_of_its_package_looks_nowhere_else(command, path):
    assert _package_places(command) == ([path], [])


@pytest.mark.parametrize(
    "name",
    ["cd", "exit", "bash", "python3", "env", "builtin", "eval", "find", "npm", "xargs"],
)
@pytest.mark.parametrize("body", ["{ echo; }", "( echo )"])
def test_a_function_that_takes_a_name_read_here_is_unclear(name, body):
    """What it does there is no longer what the name says."""
    assert len(run_targets(f"{name}() {body}; {name} a").unclear) == 1


@pytest.mark.parametrize("given", ["xargs ", "find . -exec ", "sudo xargs -n1 "])
def test_a_command_given_through_too_many_programs_is_unclear(given):
    """Each is read again for the next, so a thousand of them would take seconds."""
    assert _read(f"ls | {given * 8}./x.sh") == ([f"{_HOME}/x.sh"], [])
    paths, unclear = _read(f"ls | {given * 3_000}./x.sh")
    assert paths == [] and len(unclear) == 1


@pytest.mark.parametrize(
    "code", ["cd a", "go() { cd a; }", "PATH=/opt/t:$PATH", "HOME=/srv", "CDPATH=/srv"]
)
def test_code_that_eval_runs_may_leave_the_shell_elsewhere(code):
    """What comes after is then looked for from the wrong folder, or on the wrong
    PATH. A shell of its own takes that with it."""
    after = "go; ./x.sh; ~/x.sh; bash y.sh"
    assert run_targets(f"eval '{code}'; {after}").unclear == [f"eval '{code}'"]
    assert run_targets(f"bash -c '{code}'; ./x.sh; ~/x.sh").unclear == []


def test_a_command_too_long_to_judge_is_not_read():
    targets = run_targets("bash x.sh # " + "x" * 64_000)
    assert _paths(targets) == []
    assert len(targets.unclear) == 1


@pytest.mark.parametrize("count, too_many", [(250, False), (251, True), (3_000, True)])
@pytest.mark.parametrize(
    "command, joint",
    [
        ("./{}", ";./"),
        ("node --test ./{}", " "),
        (r"find . -exec ./{} \;", r" \; -exec ./"),
    ],
)
def test_only_so_many_files_are_looked_for(command, joint, count, too_many):
    """Each is named in every folder it may run from, so a short command can name
    more of them than there is room for."""
    names = joint.join(str(n) for n in range(count))
    targets = run_targets(f"cd a; {command.format(names)}")
    assert targets.too_many is too_many
    assert len(_paths(targets)) == min(2 * count, 502)
    assert targets.unclear == []


def test_a_script_run_again_and_again_is_looked_up_once(monkeypatch):
    """In 16 folders, with 22 more on PATH in each, every run is hundreds of paths."""
    resolve = Mock(side_effect=resolve_path)
    monkeypatch.setattr(file_finder, "resolve_path", resolve)
    folders = "; ".join(f"cd /{n}" for n in range(15))
    path = ":".join(f"t{n}" for n in range(22))
    targets = run_targets(f"{folders}; PATH={path}; " + "source x.sh 1; " * 1_000)
    assert len(_paths(targets)) == 16 + len(_ON_PATH) + 16 * 22
    assert resolve.call_count < 100


def test_every_unclear_run_is_named():
    """The judges are told of each. Only the card has no room for them all."""
    unclear = run_targets("; ".join(f"bash $X{n}" for n in range(12))).unclear
    assert unclear == [f"bash $X{n}" for n in range(12)]


def test_a_long_unclear_run_is_named_by_its_start():
    (named,) = run_targets("bash $X " + "a" * 5_000).unclear
    assert named == "bash $X " + "a" * 192 + "…"


@pytest.mark.parametrize("opened", ["$(", "(", "((", "$((x;", "${a:-", "{ ", "if "])
def test_nesting_too_deep_to_read_is_unclear_not_an_error(opened):
    """A crash here would refuse the call, and in shadow lose the judgement."""
    targets = run_targets("./x.sh; " + opened * 10_000)
    assert _paths(targets) == [f"{_HOME}/x.sh"]
    assert len(targets.unclear) == 1
