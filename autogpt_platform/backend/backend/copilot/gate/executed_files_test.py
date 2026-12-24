"""What one command runs, by its program and that program's options."""

import pytest

from backend.copilot.gate.executed_files import Run, run_of, set_in_sum
from backend.copilot.gate.program_options import Unclear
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
    assert run_of(_only_command_in(command)) == Run(files=files)


def _only_command_in(text: str) -> SimpleCommand:
    (command,) = [step.command for step in read_syntax(text).steps if step.command]
    return command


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
    assert run_of(_only_command_in(command)) == run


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
        # Ruby reads letters, and `-e` takes the rest of them.
        "ruby -verbose x.rb",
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
    assert run_of(_only_command_in(command)) == Run()


@pytest.mark.parametrize(
    "command",
    [
        # An option nobody listed may take the next word, so the file is unknown.
        "python --weird x.py",
        "bash --unknown x.sh",
        "bash -ez x.sh",
        "node --some-new-flag x.js",
        "perl -e1 -d",
        # These run it in another folder, or run something else.
        "env -C /tmp bash x.sh",
        "env --chdir=/tmp bash x.sh",
        "env --split-string='bash y.sh' x.sh",
        "sudo -i bash x.sh",
        "sudo -D /srv bash x.sh",
        "sudo --chroot=/srv ./x.sh",
        "node --run=build",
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


def test_a_sum_may_set_what_it_names_but_not_what_it_fills_in():
    names = set_in_sum("a = b++ + !c++ + 0xd + $e + ${#f} + ${!g} + ${h:-1}")
    assert names == ["a", "b", "c"]
