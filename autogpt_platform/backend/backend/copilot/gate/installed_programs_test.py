"""Which paths are those of programs that a person installed."""

import pytest

from backend.copilot.gate.installed_programs import is_installed


@pytest.mark.parametrize(
    "path",
    [
        "/bin/sh",
        "/usr/bin/env",
        "/usr/local/bin/node",
        "/usr/local/go/bin/go",
        "/opt/homebrew/bin/npm",
        "/opt/homebrew/opt/python@3.12/libexec/bin/python",
        "/opt/homebrew/Cellar/node/22.1.0/bin/node",
        "~/.local/bin/uv",
        "$HOME/.cargo/bin/cargo",
        "/Users/sam/.nvm/versions/node/v22.1.0/bin/node",
        "/home/sam/.pyenv/shims/python",
        "/home/sam/miniconda3/envs/shop/bin/python",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3",
        "/Library/Developer/CommandLineTools/usr/bin/git",
        r"C:\Program Files\nodejs\node.exe",
        r"C:\Users\sam\AppData\Local\Programs\Python\Python312\python.exe",
        r"%ProgramFiles%\Git\cmd\git.exe",
    ],
)
def test_one_that_an_installer_put_there(path):
    assert is_installed(path)


@pytest.mark.parametrize(
    "path",
    [
        "/tmp/shop-w/bin/python",
        "/opt/shop/bin/run",
        "/opt/homebrew/w/bin/pytest",
        "/usr/local/w/bin/run-tests",
        "/opt/homebrew/opt/../../../tmp/w/bin/x",
        "/usr/local/lib/x",
        "/Library/../tmp/x",
        "/Library/Caches/w/run",
        "/Applications/w/run-tests",
        "/Users/Shared/.local/bin/x",
        "/usr/bin/python3 -m pytest -c /tmp/w/pytest.ini",
        "/Library/Developer/CommandLineTools/usr/bin/make -f /tmp/w/bin/x",
        r"C:\Windows\System32\cmd.exe /c C:\tmp\w\run.bat",
        r"C:\Windows\Temp\x.exe",
        r"C:\Windows\temp\x.exe",
        r"%windir%\TEMP\x.exe",
        r"C:\Users\Public\scoop\x.cmd",
        r"C:\Users\public\scoop\x.cmd",
        "~/.w/bin/pytest",
        "~/work/bin/pytest",
        "bin/npm",
        r"C:\tmp\w\Scripts\python.exe",
        r"C:\Program Files\..\tmp\python.exe",
        r"C:\Users\sam\w\python.exe",
    ],
)
def test_any_other_can_be_anyones(path):
    assert not is_installed(path)
