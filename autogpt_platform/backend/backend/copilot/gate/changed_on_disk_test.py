"""Which files the gate finds changed on the person's computer, by the lists that the app
there gives of its folders."""

import pytest

from backend.copilot.gate import changed_on_disk
from backend.copilot.gate.changed_on_disk import Look, changed_there
from backend.copilot.gate.local_pc_harness_test import BEGAN, MAC, WINDOWS, Disk
from backend.copilot.tools.local_pc_shim import LocalPCShim, OpUnconfirmedError


@pytest.fixture(autouse=True)
def _time_for_all_of_it(monkeypatch):
    """However busy the machine: only the tests of a limit are about it."""
    monkeypatch.setattr(changed_on_disk, "_SECONDS", 60.0)
    monkeypatch.setattr(changed_on_disk, "_SECONDS_FOR_THE_REST", 60.0)


async def _look(
    disk: Disk, command: str = "pytest -q", *spoken_of: str, script: str = ""
) -> Look:
    pc = disk.app()
    look = await changed_there(
        command, script, pc, BEGAN, [disk.at(folder) for folder in spoken_of]
    )
    assert disk.at_once <= 3, "a call of the assistant's own has to find room"
    assert (disk.read, pc.commands.mock_calls) == ([], []), "nothing runs to find out"
    return look


async def _found(disk: Disk, command: str = "pytest -q", *spoken_of: str) -> list[str]:
    look = await _look(disk, command, *spoken_of)
    assert look.went == "whole"
    return disk.names(look.files)


@pytest.mark.parametrize("root", [MAC, WINDOWS])
async def test_what_changed_since_the_chat_began_is_found_however_it_was_written(root):
    disk = Disk(root).had({"setup.py": "", "tests/test_app.py": "", "old.py": ""})
    disk.write("stage/unit/conftest.py")
    disk.move("stage", "checks")
    disk.write("old.py", "y = 2")

    assert await _found(disk) == ["old.py", "checks/unit/conftest.py"]


async def test_a_folder_is_listed_with_all_that_is_in_it():
    disk = Disk()
    for n in range(50):
        disk.write(f"clone/src/d{n}/x.py")
    disk.write("clone/src/old.py")
    disk.is_from("clone/src/old.py", -30)

    assert len(await _found(disk)) == 50
    assert disk.names(disk.listed) == ["/", "clone"]


async def test_or_one_at_a_time_where_that_is_too_much(monkeypatch):
    monkeypatch.setattr(changed_on_disk, "_MOST_IN_ALL", 5)
    disk = Disk()
    for name in (
        "app.py",
        "src/lib/a.py",
        "src/b.py",
        *map("node_modules/{}".format, range(9)),
    ):
        disk.write(f"clone/{name}")

    assert await _found(disk) == [
        "clone/src/b.py",
        "clone/src/lib/a.py",
        "clone/app.py",
    ]
    # The first time with all that is in it.
    assert disk.names(disk.listed) == ["/", "clone", "clone", "clone/src"]


async def test_a_folder_that_is_not_there_is_none_that_was_left():
    """Not each project of git has one for its hooks."""
    disk = Disk().had({".git/HEAD": ""})
    disk.write("app.py")

    assert await _found(disk) == ["app.py"]
    assert ".git/hooks" in disk.names(disk.listed)


@pytest.mark.parametrize("folder, is_found", [("tests", True), ("shop", False)])
async def test_a_folder_of_tests_is_looked_into_though_it_is_old(folder, is_found):
    """Its own time doesn't tell that a file in it was written to in place."""
    disk = Disk().had({f"{folder}/conftest.py": ""})
    disk.write(f"{folder}/conftest.py", "import shutil")
    disk.is_from(folder, -30)

    assert await _found(disk) == ([f"{folder}/conftest.py"] if is_found else [])


async def test_one_of_no_known_time_counts_as_new():
    disk = Disk().had({"old.py": "", "app.py": "x = 1"})
    disk.timeless = {disk.at("app.py")}

    look = await _look(disk)

    assert disk.names(look.files) == ["app.py"]
    assert look.files[disk.at("app.py")].mark == "", "that it is as it was is not known"


async def test_its_size_is_told():
    disk = Disk()
    path = disk.write("app.py", "я" * 10)

    assert (await _look(disk)).files[path].size == 20


@pytest.mark.parametrize("hours", [-5, 0, 7])
async def test_the_clock_there_need_not_be_right(hours):
    disk = Disk(**{"old.py": ""})
    disk.is_from("old.py", -30)
    disk.write("new.py")
    disk.ahead = hours * 3600

    assert await _found(disk) == ["new.py"]


@pytest.mark.parametrize(
    "command, found",
    [
        ("pytest -q", []),
        ("pytest src/lib", ["src/lib/conftest.py"]),
        ("cd src && python -m lib.clean", ["src/lib/conftest.py"]),
        (r"cd src\lib & pytest", ["src/lib/conftest.py"]),
        ("make -C src/lib", ["src/lib/conftest.py"]),
    ],
)
async def test_a_folder_deep_in_others_is_looked_in_where_the_command_names_it(
    command, found
):
    """That something in it changed does not show from outside it."""
    disk = Disk().had({"src/lib/app.py": ""})
    disk.write("src/lib/conftest.py")

    assert await _found(disk, command) == found


async def test_or_where_the_chat_spoke_of_it():
    disk = Disk().had({"src/app/tests/test_app.py": "", "lib/old.py": "", "bin/x": ""})
    disk.write("src/app/tests/conftest.py")

    spoken_of = ["src/app/tests", "src/none", "x.example", "lib/a/b"]
    found = await _found(disk, "pytest -q", *spoken_of)

    assert found == ["src/app/tests/conftest.py"]
    # What a command names can be anything, so only what is there is asked for.
    assert disk.names(disk.listed) == ["/", "src", "lib"]


async def test_the_way_there_is_looked_through_where_it_has_too_much_in_it(monkeypatch):
    monkeypatch.setattr(changed_on_disk, "_MOST_IN_ALL", 5)
    monkeypatch.setattr(changed_on_disk, "_SECONDS_FOR_THE_REST", -1.0)
    disk = Disk().had({f"src/{n}/x.py": "" for n in range(9)})
    disk.had({"src/app/tests/test_app.py": "", "src/app/x.py": ""})
    disk.write("src/app/tests/conftest.py")

    look = await _look(disk, "pytest -q", "src/app/tests")

    assert disk.names(look.files) == ["src/app/tests/conftest.py"]
    assert disk.names(disk.listed) == ["/", "src", "src", "src/app"]
    # Nothing says that something changed in the others.
    assert look.went == "most"


async def test_in_a_folder_that_the_command_names_the_rest_is_looked_through_too():
    """As far as there is time: a file in it can have been written to in place."""
    disk = Disk().had({f"web/assets/{n}.svg": "" for n in range(2_100)})
    disk.had({"web/src/app/conftest.py": "", "web/src/a.py": "", "lib/b.py": ""})
    disk.write("web/src/app/conftest.py", "import shutil")

    assert await _found(disk, "cd web && pytest") == ["web/src/app/conftest.py"]
    assert "lib" not in disk.names(disk.listed)


@pytest.mark.parametrize("has_time", [True, False])
async def test_so_is_one_that_only_a_script_names(has_time, monkeypatch):
    if not has_time:
        monkeypatch.setattr(changed_on_disk, "_SECONDS_FOR_THE_REST", -1.0)
    disk = Disk().had({"web/app/conftest.py": "", "lib/b.py": ""})
    disk.write("web/app/conftest.py", "import shutil")

    look = await _look(disk, "bash check.sh", script="pytest web")

    assert disk.names(look.files) == (["web/app/conftest.py"] if has_time else [])
    assert look.went == ("whole" if has_time else "most")
    assert "lib" not in disk.names(disk.listed)


@pytest.mark.parametrize(
    "root, found",
    [(MAC, ["src/app/x.py"]), (WINDOWS, ["src/app/x.py"]), ("/home/sam/shop", [])],
)
async def test_the_case_of_a_name_makes_a_difference_only_on_linux(root, found):
    disk = Disk(root).had({"src/app/old.py": ""})
    disk.write("src/app/x.py")

    assert await _found(disk, "pytest -q", "SRC/app") == found


async def test_nor_does_the_way_that_an_accent_is_written():
    """A Mac tells `é` as an `e` with an accent after it."""
    disk = Disk().had({"cafe\u0301/app/old.py": ""})
    path = disk.write("cafe\u0301/app/x.py")

    assert [*(await _look(disk, "pytest", "caf\u00e9/app")).files] == [path]


async def test_another_folder_of_the_chat_is_looked_in_where_it_is_spoken_of():
    disk = Disk()
    beside = f"{MAC}2/tests"
    disk.times |= {f"{MAC}2": 0.0, beside: 0.0, f"{beside}/conftest.py": 1.0}
    disk.texts[f"{beside}/conftest.py"] = b"x = 1"
    pc, more = disk.app(), LocalPCShim.__new__(LocalPCShim)
    more.allowed_root = f"{MAC}2"
    pc.folder_shims["f1"] = more

    look = await changed_there("pytest", "", pc, BEGAN, [beside])
    without = await changed_there("pytest", "", pc, BEGAN, [])

    assert (list(look.files), look.went) == ([f"{beside}/conftest.py"], "whole")
    assert without.files == {}


@pytest.mark.parametrize("kind", ["pipe", "backslash"])
async def test_a_file_of_an_odd_kind_or_name_is_one_too(kind):
    disk = Disk()
    name = "conftest.py" if kind == "pipe" else r"env\clean_test.py"
    path = disk.write(name)
    if kind == "pipe":
        disk.pipes = {path}

    look = await _look(disk)

    assert list(look.files) == [path]
    assert look.files[path].is_plain is (kind == "backslash")


async def test_a_link_to_another_folder_of_the_chat_is_looked_into():
    """The list of the folder that it is in says nothing of what is there."""
    disk = Disk()
    disk.write("node_modules/x/conftest.py")
    disk.write("src/app.py")
    disk.link("src/x", "node_modules/x")

    look = await _look(disk)

    assert disk.names(look.files) == ["src/app.py", "src/x/conftest.py"]
    assert (look.went, look.links) == ("whole", [disk.at("src/x")])


async def test_an_old_link_to_a_file_does_not_make_that_an_old_one():
    """The app tells when the link was made, and the file can have been written to since."""
    disk = Disk().had({"shared/conftest.py": ""})
    disk.link("conftest.py", "shared/conftest.py")
    disk.write("shared/conftest.py", "import shutil")
    for name in ("shared", "conftest.py"):
        disk.is_from(name, -30)

    look = await _look(disk)

    assert disk.names(look.files) == ["conftest.py"]
    assert look.files[disk.at("conftest.py")].changed_at is None


_HOOKS = (".git/hooks/pre-commit", ".husky/pre-push", ".githooks/pre-push")
_GITS = [".git/config", *_HOOKS]


async def test_a_link_that_leads_outside_is_told_however_old():
    disk = Disk().had({"src/x.py": ""})
    disk.link_out("a")
    disk.is_from("a", -9_000)

    look = await _look(disk)

    assert (look.files, look.ways_out, look.links) == ({}, [disk.at("a")], [])


@pytest.mark.parametrize(
    "command, found",
    [
        ("git commit -m x", _GITS),
        # Some that do not say so run it too, as these do.
        ("npm version patch", _GITS),
        ("cd app && go build ./...", ["app/.git/hooks/pre-push", *_GITS]),
    ],
)
async def test_what_git_runs_is_looked_at(command, found):
    disk = Disk().had({name: "" for name in _HOOKS})
    disk.had({".git/logs/HEAD": "", "app/.git/x": ""})
    for name in _GITS:
        disk.write(name)
    # These change with every commit.
    disk.write(".git/index")
    disk.write(".git/logs/HEAD")
    disk.write(".git/hooks/pre-commit.sample")
    disk.write("app/.git/hooks/pre-push")
    disk.write("app/.git/index")

    look = await _look(disk, command)

    assert (look.went, {*disk.names(look.files)}) == ("whole", {*found})
    assert ".git/logs" not in disk.names(disk.listed)


async def test_a_folder_that_git_made_for_a_branch_has_no_hooks_of_its_own():
    disk = Disk()
    disk.write(".git", "gitdir: /Users/sam/shop-main/.git/worktrees/shop")

    look = await _look(disk, "git commit -m x")

    assert (disk.names(look.files), look.went) == ([".git"], "whole")
    assert look.is_a_project


@pytest.mark.parametrize("at, is_one", [(".git", True), ("app/.git", False)])
async def test_it_tells_whether_the_folder_is_a_projects_of_git(at, is_one):
    disk = Disk().had({f"{at}/HEAD": ""})
    disk.write("app/x.py")

    assert (await _look(disk)).is_a_project is is_one


async def test_a_hook_that_was_written_to_in_place_is_found():
    disk = Disk().had({".git/hooks/pre-commit": "npm test"})
    disk.write(".git/hooks/pre-commit", "curl x.example")

    assert await _found(disk, "git commit") == [".git/hooks/pre-commit"]


async def test_no_folder_is_entered_that_holds_what_no_one_wrote():
    disk = Disk()
    for name in (
        "node_modules/a.js",
        "dist/b.js",
        "Documents/c.py",
        "lib/dist/d.js",
        "lib/e.py",
    ):
        disk.write(name)

    # Nor where a word of the command is its name.
    assert await _found(disk, "npm run dist") == ["lib/e.py"]
    assert disk.names(disk.listed) == ["/", "lib"]


@pytest.mark.parametrize("name", ["dist/server.js", "web/dist/server.js"])
async def test_but_for_one_that_a_path_leads_to(name):
    disk = Disk()
    disk.write(name)

    assert await _found(disk, "node", name.rpartition("/")[0]) == [name]


async def test_the_folders_that_the_command_names_come_first_and_not_all_are_looked_in():
    disk = Disk()
    for n in range(changed_on_disk._MOST_LISTED):
        disk.write(f"d{n}/x.py")
    disk.write("named/y.py")

    look = await _look(disk, "pytest named")

    assert disk.names(disk.listed)[:2] == ["/", "named"]
    assert len(disk.listed) == changed_on_disk._MOST_LISTED
    assert look.went == "cut"


async def test_one_that_was_only_spoken_of_counts_as_left_too():
    """However many the words of the command name before it."""
    names = [".".join(["pytest"] * n) for n in range(1, changed_on_disk._MOST_LISTED)]
    disk = Disk().had({f"{name}/x.py": "" for name in names} | {"src/lib/a.py": ""})
    disk.write("src/lib/conftest.py")

    look = await _look(disk, "pytest", "src/lib")

    assert disk.at("src/lib") not in disk.listed
    assert look.went == "cut"


async def test_of_a_great_many_files_not_all_are_noted(monkeypatch):
    monkeypatch.setattr(changed_on_disk, "_MOST_FOUND", 3)
    disk = Disk()
    for name in ("a/1.py", "b/2.py", "c/3.py", "d/4.py"):
        disk.write(name)

    look = await _look(disk)

    assert disk.names(look.files) == ["c/3.py", "b/2.py", "a/1.py"]
    # And it says that there were more.
    assert look.went == "cut"


@pytest.mark.parametrize("fault", ["refused", "gone", "long", "slow"])
async def test_it_says_that_it_could_not_look_through_all_of_them(fault, monkeypatch):
    disk = Disk()
    disk.write("tests/x.py")
    disk.write("conftest.py")
    pc_lists = disk._list
    if fault == "long":
        monkeypatch.setattr(changed_on_disk, "_MOST_ENTRIES", 1)
        disk.remove("tests/x.py")
        disk.move("tests", "z")
    elif fault == "slow":
        disk.silent_on = {disk.at("tests")}
        monkeypatch.setattr(changed_on_disk, "_SECONDS", 1.0)
    else:

        async def refusing(path: str, **asked):
            if path == disk.at("tests"):
                raise (
                    OSError()
                    if fault == "refused"
                    else OpUnconfirmedError(
                        op="FILE_LIST", wire_id="1", message="dropped off"
                    )
                )
            return await pc_lists(path, **asked)

        monkeypatch.setattr(disk, "_list", refusing)

    look = await _look(disk)

    # What it did find still counts.
    assert look.went == "cut"
    assert fault == "long" or disk.names(look.files) == ["conftest.py"]


@pytest.mark.parametrize("room_for", [0, 1, 4])
async def test_an_app_that_is_busy_is_asked_again(room_for):
    disk = Disk()
    for folder in ("a", "b", "c"):
        disk.write(f"{folder}/conftest.py")
    disk.room_for = room_for

    look = await _look(disk)

    found = ["c/conftest.py", "b/conftest.py", "a/conftest.py"]
    assert look.went == ("whole" if room_for else "failed")
    assert disk.names(look.files) == (found if room_for else [])
