import pytest
from git.cmd import Git
from git.exc import GitCommandError
from git.repo.base import Repo

from forge.file_storage.base import FileStorage
from forge.utils.exceptions import CommandExecutionError

from . import GitOperationsComponent
from .git_operations import GitOperationsConfiguration


@pytest.fixture
def mock_clone_from(mocker):
    return mocker.patch.object(Repo, "clone_from")


@pytest.fixture
def git_ops_component(storage: FileStorage, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GITHUB_USERNAME", raising=False)
    monkeypatch.delenv("GITHUB_API_KEY", raising=False)
    return GitOperationsComponent(storage)


@pytest.fixture
def repo(storage: FileStorage) -> Repo:
    """A new repository in the workspace, with a file and a remote"""
    Repo.init(storage.get_path("remote.git"), bare=True)
    repo = Repo.init(storage.get_path("project"))
    repo.create_remote("origin", str(storage.get_path("remote.git")))
    storage.get_path("project/a.txt").write_text("Hello")
    return repo


def test_from_a_new_repository_to_a_push(
    git_ops_component: GitOperationsComponent, repo: Repo
):
    git = git_ops_component

    assert "a.txt" in git.git_status("project")
    assert git.git_log("project") == "No commits found"
    with pytest.raises(CommandExecutionError, match="no staged changes"):
        git.git_commit("Nothing", "project")

    git.git_add(["."], "project")
    git.git_commit("Add a file", "project")
    git.git_checkout("feature", "project", create_branch=True)
    git.git_branch("project", "other")
    git.git_push("project")

    assert "working tree clean" in git.git_status("project")
    assert git.git_log("project", oneline=True).endswith("Add a file")
    assert "* feature" in git.git_branch("project").splitlines()
    assert Repo(repo.remote().url).commit("feature") == repo.head.commit


def test_a_push_that_the_remote_rejects_is_an_error(
    git_ops_component: GitOperationsComponent, repo: Repo
):
    git_ops_component.git_add(["."], "project")
    git_ops_component.git_commit("Add a file", "project")
    git_ops_component.git_push("project")
    # The remote now has a commit that is not in the history of the next one
    repo.index.commit("Start over", parent_commits=[])

    with pytest.raises(CommandExecutionError, match="Failed to push"):
        git_ops_component.git_push("project")


def test_repositories_outside_of_the_workspace_are_left_alone(
    git_ops_component: GitOperationsComponent,
    storage: FileStorage,
    monkeypatch: pytest.MonkeyPatch,
):
    around = Repo.init(storage.root.parent)
    monkeypatch.chdir(around.working_dir)

    for path in (None, "missing"):
        with pytest.raises(CommandExecutionError, match="not in a git repository"):
            git_ops_component.git_status(path)

    storage.make_dir("linked")
    storage.get_path("linked/.git").write_text(f"gitdir: {around.git_dir}")
    with pytest.raises(CommandExecutionError, match="not in a git repository"):
        git_ops_component.git_status("linked")

    # Unless the user has allowed paths outside of the workspace, and it is one
    assert "No commits yet" in git_ops_component.git_status(str(around.working_dir))

    # Or that is what the workspace was opened for, like a folder of a project
    git_ops_component = GitOperationsComponent(storage, search_parents=True)
    assert "No commits yet" in git_ops_component.git_status()


def test_clone_auto_gpt_repository(
    git_ops_component: GitOperationsComponent,
    storage: FileStorage,
    mock_clone_from,
):
    mock_clone_from.return_value = None

    repo = "github.com/Significant-Gravitas/Auto-GPT.git"
    scheme = "https://"
    url = scheme + repo
    clone_path = storage.get_path("auto-gpt-repo")

    expected_output = f"Cloned {url} to {clone_path}"

    clone_result = git_ops_component.clone_repository(url, clone_path)

    assert clone_result == expected_output
    mock_clone_from.assert_called_once_with(url=url, to_path=clone_path, env={})


def test_clone_to_a_path_in_the_workspace(
    git_ops_component: GitOperationsComponent, storage: FileStorage, mock_clone_from
):
    git_ops_component.clone_repository("https://github.com/owner/repo.git", "repo")

    assert mock_clone_from.call_args.kwargs["to_path"] == storage.root / "repo"


def test_clone_repository_error(
    git_ops_component: GitOperationsComponent,
    storage: FileStorage,
    mock_clone_from,
):
    url = "https://github.com/this-repository/does-not-exist.git"
    clone_path = storage.get_path("does-not-exist")

    mock_clone_from.side_effect = GitCommandError(
        "clone", "fatal: repository not found", ""
    )

    with pytest.raises(CommandExecutionError):
        git_ops_component.clone_repository(url, clone_path)


def test_git_signs_in_to_repositories_that_it_cloned_from_github(
    storage: FileStorage, mock_clone_from, monkeypatch: pytest.MonkeyPatch
):
    config = GitOperationsConfiguration(github_username="me", github_api_key="key")  # type: ignore # noqa: E501
    component = GitOperationsComponent(storage, config)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "user.name")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "Me")

    component.clone_repository("https://github.com/owner/repo.git", "repo")

    clone = mock_clone_from.call_args.kwargs
    assert clone["url"] == "https://me@github.com/owner/repo.git"
    git = Git(storage.root)
    git.update_environment(**clone["env"])
    assert git.config("user.name") == "Me"
    for url, header in (
        (clone["url"], "Authorization: Basic bWU6a2V5"),
        ("https://me@www.github.com/owner/repo", "Authorization: Basic bWU6a2V5"),
        # Git has to sign in to these in its own way
        ("https://github.com/owner/repo.git", ""),
        ("https://you@github.com/owner/repo.git", ""),
        ("https://me@github.com.example.com/owner/repo", ""),
        ("http://me@github.com/owner/repo.git", ""),
    ):
        lookup = ["git", "config", "--get-urlmatch", "http.extraHeader", url]
        assert git.execute(lookup, with_exceptions=False) == header


def test_clone_non_github_host_is_refused(
    git_ops_component: GitOperationsComponent,
    storage: FileStorage,
    mock_clone_from,
):
    url = "https://evil.example.com/repo.git"
    clone_path = storage.get_path("evil-repo")

    with pytest.raises(CommandExecutionError):
        git_ops_component.clone_repository(url, clone_path)

    mock_clone_from.assert_not_called()
