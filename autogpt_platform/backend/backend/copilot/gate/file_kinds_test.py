"""What the names of files say of them, and what names a file."""

import time

import pytest

from backend.copilot.gate.file_kinds import (
    ends_as_code,
    holds_no_code,
    holds_secrets,
    is_data,
    is_loaded_by_itself,
    is_made_by_a_tool,
    is_named,
    is_settings_file,
    is_text,
    runs_in_a_shell,
    sets_up_a_tool,
    words,
)


@pytest.mark.parametrize(
    "path, is_loaded",
    [
        ("/shop/conftest.py", True),
        (r"C:\shop\tests\conftest.py", True),
        ("tests/test_app.py", True),
        ("tests/test_notes.txt", True),
        ("tests.py", True),
        ("tests/helpers.py", True),
        ("api/routes_test.go", True),
        ("src/ShopTests.cs", True),
        ("src/Card.spec.tsx", True),
        ("src/__tests__/card.js", True),
        ("Makefile", True),
        ("web/vite.config.ts", True),
        ("requirements-dev.txt", True),
        ("Dockerfile.prod", True),
        (".git/hooks/pre-commit", True),
        (".git/config", True),
        (".husky/pre-push", True),
        (".envrc", True),
        ("Procfile.dev", True),
        ("gulpfile.js", True),
        # Settings, whatever tool they are of.
        (".npmrc", True),
        (".pylintrc", True),
        ("web/.eslintrc.json", True),
        ("mypy.ini", True),
        (".cargo/config.toml", True),
        (".vscode/tasks.json", True),
        (".circleci/config.yml", True),
        (".rspec", True),
        ("phpunit.xml.dist", True),
        ("nodemon.json", True),
        ("infra/cdk.json", True),
        ("src-tauri/tauri.conf.json", True),
        (".bazelrc", True),
        ("src/Shop.csproj", True),
        ("go.mod", True),
        ("Pipfile", True),
        ("SConstruct", True),
        ("lefthook-local.yml", True),
        ("mkdocs.yml", True),
        ("melos.yaml", True),
        ("web/moon.yml", True),
        ("package-scripts.yml", True),
        ("process-compose.yaml", True),
        ("devbox.json", True),
        ("web/jsconfig.json", True),
        ("import_map.json", True),
        ("flake.nix", True),
        (".git/index", False),
        (".git/hooks/pre-commit.sample", False),
        ("Gemfile.lock", False),
        ("Pipfile.lock", False),
        ("config", False),
        # Any module has one, so it would stand before the others.
        ("shop/__init__.py", False),
        ("my_conftest.py", False),
        ("latest.py", False),
        ("notes.txt", False),
        ("tests/orders.csv", False),
        ("data/orders.json", False),
        (".env.local", False),
        ("package.json.md", False),
    ],
)
def test_what_a_tool_loads_by_itself(path, is_loaded):
    assert is_loaded_by_itself(path) is is_loaded


@pytest.mark.parametrize("path", ["tests/test_app.py", "src/Card.spec.tsx", "app.py"])
def test_a_test_changes_nothing_of_what_else_a_tool_loads(path):
    assert not sets_up_a_tool(path)
    assert sets_up_a_tool("tests/conftest.py")


@pytest.mark.parametrize(
    "path, said, is_it",
    [
        ("tools/sync.py", "from tools.sync import push", True),
        (r"C:\shop\tools\sync.py", "import sync", True),
        ("src/OrderList.tsx", "import x from './OrderList'", True),
        ("api/user.service.ts", "from './user.service'", True),
        ("tools/sync.py", "import tools", False),
        # One name in the ways that it can be written.
        ("app/models/order_list.rb", "OrderList.new", True),
        ("order-list.js", "import order_list", True),
        ("sync.py", "import ｓｙｎｃ", True),
        # Some stand for the folder that they are in.
        ("tools/__init__.py", "import tools", True),
        ("web/cart/index.ts", "from '../cart'", True),
        ("shop/orders/total.go", 'import "x.example/shop/orders"', True),
        ("shop/orders/total.py", "import orders", False),
        ("index.js", "node index.js", True),
        # A compiler adds to the name.
        ("helper.cpython-312-darwin.so", "import helper", True),
        ("helper.pyc", "import helper", True),
        ("out/Main$Row.class", "java Main", True),
        ("bin/deploy", "./bin/deploy", True),
        # Of one with no word in it nobody can tell.
        ("lib/$.js", "import '../lib/$.js'", True),
    ],
)
def test_what_names_a_file(path, said, is_it):
    assert is_named(path, words(said)) is is_it


@pytest.mark.parametrize(
    "name", ["$" * 60_000, "." * 60_000, "/.a" * 20_000], ids=["signs", "dots", "deep"]
)
def test_a_long_name_takes_no_time(name):
    started = time.thread_time()

    is_named(name, set())
    sets_up_a_tool(name)

    assert time.thread_time() - started < 5


@pytest.mark.parametrize(
    "path, is_it",
    [
        ("Main.class", True),
        ("build/main.o", True),
        ("yarn.lock", True),
        ("web/package-lock.json", True),
        ("go.sum", True),
        # Python loads them in the place of a source.
        ("helper.pyc", False),
        ("helper.cpython-312-darwin.so", False),
        ("package.json", False),
    ],
)
def test_what_a_tool_makes_again_and_again(path, is_it):
    assert is_made_by_a_tool(path) is is_it


@pytest.mark.parametrize(
    "path, is_one",
    [
        ("/shop/.env", True),
        (".env.local", True),
        ("prod.env", True),
        (".envrc", True),
        (".dev.vars", True),
        (".npmrc", True),
        ("env.py", False),
        ("prod.env.example.ts", False),
        ("environment.yml", False),
        # A value in one of these can stand on a line of its own.
        (".env.json", False),
        (".env.yaml", False),
    ],
)
def test_what_is_shown_without_its_values(path, is_one):
    assert is_settings_file(path) is is_one


@pytest.mark.parametrize(
    "path, is_secret",
    [
        ("deploy/server.pem", True),
        ("id_ed25519", True),
        ("credentials", True),
        ("secrets.yaml", True),
        ("prod.tfvars", True),
        ("infra/terraform.tfstate.backup", True),
        (".netrc", True),
        (".pgpass", True),
        (".docker/config.json", True),
        ("kubeconfig-prod.yaml", True),
        (".git-credentials", True),
        ("aws_credentials", True),
        ("application_default_credentials.json", True),
        ("client_secret_1.json", True),
        ("token.json", True),
        ("gmail_token.json", True),
        ("auth.json", True),
        ("gcp-service-account.json", True),
        ("upload.jks", True),
        (".env.json", True),
        ("prod.env.yaml", True),
        ("secrets.ini", True),
        (".streamlit/secrets.toml", True),
        ("prod.credentials.json", True),
        ("db-secret.conf", True),
        # Whatever else a folder that a dot hides has in it.
        (".streamlit/client_secret_1.json", True),
        (".config/gcp-service-account.json", True),
        ("credentials-prod.ini", True),
        ("auth.toml", True),
        # Code, whatever else it is called, and what a tool runs by itself.
        ("secrets_helper.py", False),
        ("credentials.ts", False),
        ("id_utils.py", False),
        ("tokens.py", False),
        ("tests/test_secret.txt", False),
        ("secret.mk", False),
        # Shown, but for the values in it.
        (".env", False),
        ("keys.json", False),
        ("config.json", False),
        ("author.json", False),
        ("accounts.json", False),
        ("docker-compose.secrets.yml", False),
        ("compose.secrets.yaml", False),
        ("compose-secrets.yaml", False),
        ("Taskfile.auth.yml", False),
        ("Taskfile-auth.yml", True),
        (".github/workflows/auth.yml", False),
        (".github/auth.yml", True),
        (".github/workflows/secrets.json", True),
        (".config/workflows/auth.yml", True),
        ("composer-secret.json", True),
        ("composer-secret.yaml", True),
        ("compose-secrets.ini", True),
        ("workflows/auth.yml", True),
        ("secretary.json", False),
    ],
)
def test_what_no_model_is_shown(path, is_secret):
    assert holds_secrets(path) is is_secret


@pytest.mark.parametrize(
    "path, is_none",
    [
        ("notes.txt", True),
        ("orders.csv", True),
        ("photo.JPG", True),
        ("src/.DS_Store", True),
        ("desktop.ini", True),
        ("yarn.lock", False),
        ("helper.pyc", False),
        ("requirements.txt", False),
        ("CMakeLists.txt", False),
        ("test_notes.txt", False),
        ("run", False),
        ("settings.toml", False),
        ("app.py", False),
        ("orders.json", False),
        # Some sites run what is in their pages.
        ("docs/intro.md", False),
        ("templates/home.html", False),
        ("a.xyz", False),
    ],
)
def test_what_is_text_or_media(path, is_none):
    assert holds_no_code(path) is is_none


@pytest.mark.parametrize(
    "path, is_it",
    [
        ("notes.txt", True),
        ("orders.CSV", True),
        ("run.log", True),
        ("photo.jpg", False),
        ("requirements.txt", False),
        ("notes.md", False),
    ],
)
def test_what_a_tool_runs_only_where_it_is_told_to(path, is_it):
    assert is_text(path) is is_it


@pytest.mark.parametrize(
    "path, is_it",
    [
        ("orders.json", True),
        ("docs/intro.md", True),
        ("notes.txt", True),
        ("requirements.txt", False),
        ("schema.sql", False),
        ("a.yaml", False),
        ("run", False),
    ],
)
def test_what_nothing_runs(path, is_it):
    assert is_data(path) is is_it


@pytest.mark.parametrize(
    "path, is_it",
    [
        ("run.sh", True),
        ("Makefile", True),
        ("package.json", True),
        (".git/hooks/pre-commit", True),
        ("vite.config.ts", False),
        ("app.py", False),
        ("notes.xyz", False),
    ],
)
def test_what_has_commands_for_a_shell(path, is_it):
    assert runs_in_a_shell(path) is is_it


def test_a_program_can_have_no_ending():
    assert (ends_as_code("app.py"), ends_as_code("bin/npm")) == (True, False)
