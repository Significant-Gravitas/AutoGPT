"""What one command runs, by its program and that program's options."""

import pytest

from backend.copilot.gate.executed_files import Run, run_of, set_in_sum
from backend.copilot.gate.program_options import ITEMS, Unclear
from backend.copilot.gate.shell_syntax import SimpleCommand, read_syntax


@pytest.mark.parametrize(
    "command, files",
    [
        # An option's value is never taken for the script.
        ("sh -e ./setup.sh", ["./setup.sh"]),
        ("bash -o posix ./x.sh", ["./x.sh"]),
        ("bash -euo pipefail ./x.sh", ["./x.sh"]),
        # A shell's `-o` takes the next word, whatever letters come with it.
        ("bash -oe pipefail ./x.sh", ["./x.sh"]),
        ("bash -P -O extglob ./x.sh", ["./x.sh"]),
        ("zsh -e ./x.sh", ["./x.sh"]),
        ("python -W ignore x.py", ["x.py"]),
        ("python3.12 -X dev -u x.py", ["x.py"]),
        ("python3.9.1 x.py", ["x.py"]),
        ("python -Wignore x.py", ["x.py"]),
        ("python -uWignore x.py", ["x.py"]),
        ("node --require y x.js", ["x.js"]),
        ("ts-node -P tsconfig.json x.ts", ["x.ts"]),
        ("ruby -I lib -rjson x.rb", ["x.rb"]),
        ("perl -Mstrict -w x.pl", ["x.pl"]),
        # These take only what is in their own word: `-pie` has no `-e`.
        ("perl -pie x.pl y.txt", ["x.pl"]),
        ("perl -aFe x.pl y.txt", ["x.pl"]),
        ("perl -i.bak -x x.pl y.txt", ["x.pl"]),
        ("perl -D x.pl", ["x.pl"]),
        # A number is in it too, and more letters may follow.
        ("perl -0777pie x.pl y.txt", ["x.pl"]),
        ("perl -l012w x.pl", ["x.pl"]),
        ("perl -0xFFe x.pl", ["x.pl"]),
        ("perl -l0x41 x.pl", ["x.pl"]),
        # Ruby's `-v` turns on warnings and still runs the script.
        ("ruby -v x.rb", ["x.rb"]),
        ("php -d display_errors=1 -f x.php", ["x.php"]),
        ("php -fx.php y.php", ["x.php"]),
        ("php --file=x.php y.php", ["x.php"]),
        # A module an option loads runs too, unless it is a package's.
        (
            "node -r ./hook.js --max-old-space-size=4096 -r dotenv/config app.js",
            ["./hook.js", "app.js"],
        ),
        (
            "node --test --import=./a.mjs --test-reporter ./b.mjs --test-reporter=dot c.mjs",
            ["./a.mjs", "./b.mjs", "c.mjs"],
        ),
        ("ruby -r./hook x.rb", ["./hook", "./hook.rb", "x.rb"]),
        ("ts-node -C ./ts.js -p x.ts", ["./ts.js", "x.ts"]),
        # Of these, some take a path whatever it looks like.
        (
            "node --test --test-global-setup=setup --test-global-setup b.js c.mjs",
            ["setup", "b.js", "c.mjs"],
        ),
        ("bash --rcfile rc -i ./x.sh", ["rc", "./x.sh"]),
        # A shell takes its long options with one dash too.
        ("bash -noprofile -norc ./x.sh", ["./x.sh"]),
        ("bash -rcfile rc -i ./x.sh", ["rc", "./x.sh"]),
        ("node --snapshot-blob=app.blob x.js", ["app.blob", "x.js"]),
        # Options go on after the code, up to an argument.
        ("node -r ./hook.js -e 'x()'", ["./hook.js"]),
        (
            "node -e 'x()' -r ./hook.js --import ./b.mjs y.js -r ./z.js",
            ["./hook.js", "./b.mjs"],
        ),
        ("node -pe 1 --require=./hook.js", ["./hook.js"]),
        ("ruby -e 1 -r ./hook.rb x.rb", ["./hook.rb"]),
        ("php -B 1 -F x.php", ["x.php"]),
        # Node's `-p` has code only in a next word that is no option.
        ("node -p 1 x.js", []),
        ("node -p -r ./hook.js x.js", ["./hook.js", "x.js"]),
        ("node -p -- x.js", ["x.js"]),
        ("node --print=1 -- x.js", ["x.js"]),
        ("node --print=1 -r ./hook.js x.js", ["./hook.js", "x.js"]),
        ("ts-node -p x.ts", ["x.ts"]),
        # Told to go on to a prompt, they run what feeds stdin, and Node the file.
        ("python3 -i x.py < y.py", ["x.py", "y.py"]),
        ("python3 -ic 'x()' < y.py", ["y.py"]),
        ("python3 -icprint < y.py", ["y.py"]),
        ("node -i -e 'x()' x.js < y.js", ["x.js", "y.js"]),
        # Node loads its modules even to print its help.
        ("node --help -r ./hook.js", ["./hook.js"]),
        # Node and its like find a file without the end of its name.
        ("node server", ["server", "server.js"]),
        (
            "tsx watch src/index",
            ["src/index", "src/index.ts", "src/index.tsx", "src/index.js"],
        ),
        # Prefixes and their options.
        ("sudo -u root ./x.sh", ["./x.sh"]),
        ("sudo -nu root A=1 ./x.sh", ["./x.sh"]),
        ("timeout -s KILL 30 python x.py", ["x.py"]),
        ("timeout -k5 30 python x.py", ["x.py"]),
        ("FOO=1 env -u BAR nice -n 5 node app.js", ["app.js"]),
        ("env - A=1 ./x.sh", ["./x.sh"]),
        # `env` and `sudo` take any name for a variable's, where a shell does not.
        ("env a.b=1 'c d=2' ./x.sh", ["./x.sh"]),
        ("sudo ./a=1 ./x.sh", ["./x.sh"]),
        ("sudo /a=1/x.sh ./y.sh", ["/a=1/x.sh"]),
        ("sudo ~/a=1/x.sh ./y.sh", ["~/a=1/x.sh"]),
        ("nice ./a=1/x.sh ./y.sh", ["./a=1/x.sh"]),
        # A value the shell works out is taken to be there.
        ("nice -n$N ./x.sh", ["./x.sh"]),
        ("timeout $T ./x.sh", ["./x.sh"]),
        ("/usr/bin/env python x.py", ["x.py"]),
        ("/usr/bin/time -v ./y.sh", ["./y.sh"]),
        # `--` ends the options of either, and a lone `-` a shell's.
        ("env -- bash -- ./x.sh", ["./x.sh"]),
        ("bash - ./x.sh", ["./x.sh"]),
        # Code on stdin is the file that runs, and the words after are its arguments.
        ("bash < x.sh", ["x.sh"]),
        ("bash 00< x.sh", ["x.sh"]),
        ("bash < x.sh >&2 3>&1", ["x.sh"]),
        ("bash -s prod < x.sh", ["x.sh"]),
        ("sh -es < x.sh", ["x.sh"]),
        ("python -u - data.csv < x.py", ["x.py"]),
        ("node - --fast < x.js", ["x.js"]),
        # A named script wins over stdin, which is then its data.
        ("bash < data.txt ./x.sh", ["./x.sh"]),
        # A shell that also gets another option may run the script it checks.
        ("bash -n +o noexec ./x.sh", ["./x.sh"]),
        ("bash -ni ./x.sh", ["./x.sh"]),
        # Node loads its modules to check a file too.
        ("node --check -r ./hook.js x.js", ["./hook.js"]),
        # Its debugger runs the file, whatever options come before it.
        ("node inspect x.js", ["x.js"]),
        ("node --check inspect x.js", ["x.js"]),
        ("node -e 1 inspect x.js", ["x.js"]),
        ("node -p 1 inspect --port=0 x.js", ["x.js"]),
        ("node -- inspect --port=0 x.js", ["x.js"]),
        ("node --check -- inspect -r ./hook.js x.js", ["./hook.js", "x.js"]),
        # In another folder, a program of that name may do more than check.
        ("./bash -n ./x.sh", ["./x.sh"]),
        ("~/bin/node --check x.js", ["x.js"]),
        # Perl runs some of a script to check it.
        ("perl -c x.pl", ["x.pl"]),
        # Every test file named runs, in whichever order the options come.
        (
            "node --test --test-name-pattern 'a b' a.test.mjs b.test.js",
            ["a.test.mjs", "b.test.js"],
        ),
        ("node --test a.test.mjs --test-only", ["a.test.mjs"]),
        # Whatever its name; a folder without its slash is then read, and fails.
        ("node --test checks a.txt", ["checks", "a.txt"]),
    ],
)
def test_a_run_names_its_files(command, files):
    assert _run_of(command) == Run(files=files)


def _only_command_in(text: str) -> SimpleCommand:
    (command,) = [step.command for step in read_syntax(text).steps if step.command]
    return command


def _run_of(text: str) -> Run:
    """What its one command runs, whatever the text of its files is read as."""
    return run_of(_only_command_in(text)).model_copy(update={"reads": ""})


@pytest.mark.parametrize(
    "command, reads",
    [
        # Whatever a shell is given is code for it, as read here.
        ("bash x.sh", "shell"),
        ("sh -e ./x.sh", "shell"),
        ("source x.sh", "shell"),
        (". ./x.sh", "shell"),
        ("bash --rcfile rc -i", "shell"),
        ("dash < x.sh", "shell"),
        # A program is, if its first line says so.
        ("./x.sh", "program"),
        ("sudo timeout 5 ~/bin/deploy", "program"),
        # Another shell's is not read as it reads it, and no other program's is code.
        ("zsh x.sh", ""),
        ("python3 x.py", ""),
        ("node x.js", ""),
        ("ls", ""),
    ],
)
def test_the_text_of_a_file_is_read_on_as_what_runs_it_takes_it_for(command, reads):
    assert run_of(_only_command_in(command)).reads == reads


@pytest.mark.parametrize(
    "command, run",
    [
        ("bash -e x.sh", Run(files=["x.sh"], on_path="x.sh")),
        # `source` looks on PATH before its own folder, and bash after.
        ("source x.sh 1", Run(files=["x.sh"], on_path="x.sh", path_first=True)),
        (". x.sh", Run(files=["x.sh"], on_path="x.sh", path_first=True)),
        ("bash --init-file rc x.sh", Run(files=["rc", "x.sh"], on_path="x.sh")),
        ("bash -s - --yes", Run()),
        # A lone `-` ends the options, so this is the name of a file.
        ("bash - -e", Run(files=["-e"], on_path="-e")),
        # The code comes after the options, one of which may take a word before it.
        ("bash -ec './x.sh' y.sh", Run(code="./x.sh")),
        ("bash -cuo pipefail ./x.sh", Run(code="./x.sh")),
        ("bash -c -e -- ./x.sh", Run(code="./x.sh")),
        ("bash --rcfile rc -ic ./x.sh", Run(files=["rc"], code="./x.sh")),
        ("sh -c", Run()),
    ],
)
def test_a_shell_finds_a_script_by_its_name_or_is_given_code(command, run):
    assert _run_of(command) == run


@pytest.mark.parametrize(
    "command",
    [
        # Inline code is in the command itself; a module is not a file here.
        "python -c 'print(1)' x.py",
        "python -cprint x.py",
        "node -e 'x()' y.js",
        "node --eval='x()' y.js",
        "node -r ts-node/register --import tsx -e 'x()'",
        "node --test -e 'x()'",
        "node -e 'x()' -- -r ./hook.js",
        "tsx -p 'x()' y.ts",
        # Node ignores the `1`, and runs the next word as code.
        "node --print=1 x.js",
        "perl -lne 'print 1' data.txt",
        "perl -e1 -w x.pl",
        "perl -0777 -i.bak -pe 's/a/b/' data.txt",
        "perl -i -0pe 's/a/b/' data.txt",
        "perl -F: -lane 'print $F[0]' data.txt",
        "perl -CSD -l012ne 'print 1' data.txt",
        "php -r 'echo 1;' x.php",
        "python -m http.server",
        # What follows a module's name is for the module.
        "python -mjson.tool --indent 2 x.json",
        "command -v jq",
        "7z x a.zip ./x.sh",
        "bash -s",
        # A version or help print runs no file, one named after it included.
        "python3 --version",
        "python -V app.py",
        "node -v app.js",
        "./bin/node --version",
        "tsx --version",
        "bash --help x.sh",
        "ruby --version x.rb",
        "perl --version x.pl",
        "perl -V:version x.pl",
        "php --version x.php",
        # Ruby reads letters, and `-e` takes the rest of them.
        "ruby -verbose x.rb",
        # Only the syntax of the file is checked, and the words after it are for it.
        "bash -n x.sh",
        "bash -n src/*.sh $X",
        "sudo sh -n -- ./x.sh",
        "bash -n < x.sh",
        "bash -n x.sh < y.sh",
        "node --check x.js",
        "node -c server",
        "node -i --check x.js",
        "/usr/bin/node --check x.js",
        "/bin/bash -n x.sh",
        "php -l x.php",
        # Here it is a file of that name.
        "node --check ./inspect x.js",
        # Node looks for the tests itself, as `npm test` does.
        "node --test",
        "node --test tests/",
        "node --test .",
        # Not a run.
        "cat x.sh",
        "echo bash x.sh",
        "[ -x ./x.sh ]",
    ],
)
def test_other_commands_run_no_file(command):
    assert _run_of(command) == Run()


@pytest.mark.parametrize(
    "command",
    [
        # An option nobody listed may take the next word, so the file is unknown.
        "python --weird x.py",
        "bash --unknown x.sh",
        "bash -ez x.sh",
        "node --some-new-flag x.js",
        "perl -e1 -d",
        "perl -0777z x.pl",
        "perl -l8 x.pl",
        # These run it in another folder, or run something else.
        "env -C /tmp bash x.sh",
        "env --chdir=/tmp bash x.sh",
        "env --split-string='bash y.sh' x.sh",
        "sudo -i bash x.sh",
        "sudo -D /srv bash x.sh",
        "sudo --chroot=/srv ./x.sh",
        "node --run=build",
        # Short for one that does, or for one that takes a file.
        "env --chd=/tmp bash x.sh",
        "xargs --arg-f=names bash -s -- < x.sh",
        # A shell that does not read its code as it is read here.
        "bash -P -c 'cd l/..; ./x.sh'",
        "bash -eo physical -c 'cd l/..; ./x.sh'",
        "bash -O lastpipe -c 'true | cd a; ./x.sh'",
        "bash --posix -c ./x.sh",
        "bash -posix -c ./x.sh",
        "zsh -c ./x.sh",
        "ts-node --cwd /srv x.ts",
        "ts-node --cwd=/srv x.ts",
        "ruby -C /srv x.rb",
        "php -d auto_prepend_file=./y.php x.php",
        # Sudo takes more options after a variable.
        "sudo A=1 -u root ./x.sh",
        # A number is no program, so a variable stands where it should.
        "timeout $OPTIONS 0.5m ./x.sh",
        "nice -n$N 5 ./x.sh",
        # With `-c` and `-s`, some shells run what feeds stdin as well.
        "sh -cs 'date' < x.sh",
        "sh -s -c 'date' < x.sh",
        "node --import file:///srv/x.mjs app.js",
        # The name of a test, but Node may give it to one as an option.
        "node --test -- --require=./hook.js",
        # Redirections apply left to right: which one feeds the code is unclear.
        "bash < first.sh < second.sh",
        "bash <<EOF < x.sh\necho hi\nEOF",
    ],
)
def test_a_run_that_cannot_be_told_is_unclear(command):
    with pytest.raises(Unclear):
        run_of(_only_command_in(command))


@pytest.mark.parametrize(
    "command, given",
    [
        # The items come after the command's own words, or one of them at a time.
        ("xargs -P 4 ./x.sh a", [["./x.sh", "a", ITEMS]]),
        ("xargs -n1 -P 4 ./x.sh a", [["./x.sh", "a", "{}"]]),
        ("xargs -L 2 --max-args=01 bash", [["bash", "{}"]]),
        ("xargs -n 1 -L 1 bash", [["bash", ITEMS]]),
        ("xargs -n1 -n 2 bash", [["bash", ITEMS]]),
        ("xargs -d '\\n' -E end -s 9 -L 2 bash", [["bash", ITEMS]]),
        (
            "sudo -n xargs -0 --max-procs 2 --delimiter=, env A=1 ./x.sh",
            [["env", "A=1", "./x.sh", ITEMS]],
        ),
        ("xargs -- -n1", [["-n1", ITEMS]]),
        # With a mark, they stand where it is, and none comes after: the last mark given.
        ("xargs -I{} bash {} 1", [["bash", "{}", "1"]]),
        ("xargs -I % -I @ bash %@ @", [["bash", "%{}", "{}"]]),
        ("xargs -i --replace=X cp X aXb", [["cp", "{}", "a{}b"]]),
        ("xargs -L 1 -n2 -I % cp % a", [["cp", "{}", "a"]]),
        # Told to take them by lines or by count after that, it has no mark again, but
        # for a count of one.
        ("xargs -I % -L 1 cp % a", [["cp", "%", "a", ITEMS]]),
        ("xargs -I % --max-lines cp %", [["cp", "%", ITEMS]]),
        ("xargs -I % -n 2 cp %", [["cp", "%", ITEMS]]),
        ("xargs -I % --max-args=01 cp %", [["cp", "{}"]]),
        # Given none, it prints the items, as it does its help.
        ("xargs", []),
        ("xargs -0 -n 1", []),
        ("xargs --help ./x.sh", []),
        # Before a `+`, `find` puts as many files as there is room for.
        (
            "find . -name '*.sh' -exec bash {} \\; -exec ./x.sh {} +",
            [["bash", "{}"], ["./x.sh", ITEMS]],
        ),
        # A `+` ends it only after a `{}`, and never an `-ok`.
        ("find . -exec echo + {} + b", [["echo", "+", ITEMS]]),
        ("find . -ok echo {} + \\; -print", [["echo", "{}", "+"]]),
        ("find . -exec echo", [["echo"]]),
        ("find . -type f", []),
    ],
)
def test_a_program_given_a_command_runs_it_in_its_place(command, given):
    run = run_of(_only_command_in(command))
    assert [command.words for command in run.commands] == given
    assert run == Run(commands=run.commands)


@pytest.mark.parametrize("count", ["$N", "²", "x", "''"])
def test_a_count_that_cannot_be_told_leaves_the_mark_of_xargs_unclear(count):
    with pytest.raises(Unclear):
        run_of(_only_command_in(f"xargs -I % -n {count} ./x.sh %"))


def test_a_count_too_long_for_a_number_is_not_one():
    (given,) = run_of(
        _only_command_in(f"xargs -I % -n {'1' * 5_000} ./x.sh %")
    ).commands
    assert given.words == ["./x.sh", "%", ITEMS]


def test_a_count_does_not_matter_where_xargs_has_no_mark():
    (given,) = run_of(_only_command_in("xargs -n $N ./x.sh %")).commands
    assert given.words == ["./x.sh", "%", ITEMS]


def test_the_code_of_a_command_given_stays_with_its_word():
    """So what a shell is given under `xargs` or `find` is read as its code."""
    (given,) = run_of(_only_command_in("xargs -n1 sh -ec 'a  b' _")).commands
    assert run_of(given).code == "a  b"
    (given,) = run_of(
        _only_command_in("find . -print -exec sh -c 'a  b' {} +")
    ).commands
    assert run_of(given).code == "a  b"


def test_an_execdir_of_find_runs_elsewhere():
    run = run_of(_only_command_in("find . -execdir ./x.sh {} + -okdir ./y.sh \\;"))
    assert [command.words for command in run.elsewhere] == [
        ["./x.sh", ITEMS],
        ["./y.sh"],
    ]
    assert run.commands == []


@pytest.mark.parametrize(
    "command, code",
    [
        ("eval './x.sh  a'", "./x.sh  a"),
        ("eval ./x.sh '&&' ./y.sh", "./x.sh && ./y.sh"),
        ("eval -- -x", "-x"),
        ("command eval 'a'", "a"),
        # Printed by a substitution, in whole or in part, it is not here to read.
        ('eval "$(ssh-agent)"', None),
        ("eval a `b`", None),
        ("eval", None),
    ],
)
def test_eval_is_given_code_for_the_shell_itself(command, code):
    # A substitution's own command comes before the one it is in.
    *_, evaled = [step.command for step in read_syntax(command).steps if step.command]
    assert run_of(evaled) == Run(code=code, in_this_shell=code is not None)


@pytest.mark.parametrize(
    "command, package",
    [
        ("npm install", True),
        ("sudo -n npm --prefix app ci", True),
        ("npm view react", False),
        ("npm test -w app", False),
    ],
)
def test_npm_runs_a_package_and_no_file_it_must_be_shown_with(command, package):
    run = run_of(_only_command_in(command))
    assert (run.package is not None) is package
    assert run == Run(package=run.package)


def test_a_sum_may_set_what_it_names_but_not_what_it_fills_in():
    names = set_in_sum("a = b++ + !c++ + 0xd + $e + ${#f} + ${!g} + ${h:-1}")
    assert names == ["a", "b", "c"]
