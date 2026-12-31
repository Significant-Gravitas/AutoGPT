"""What in the code of a call counts as a key or a password, and when a summary repeats it."""

import time

import pytest

from backend.copilot.gate.passwords import has_a_key, repeats_a_key

_K = "k3y" * 12


@pytest.mark.parametrize(
    "code, key",
    [
        ("git clone https://sam:hunter2@x.example/a.git", "hunter2"),
        ("redis-cli -u redis://:hunter2@cache:6379", "hunter2"),
        ("git clone https://abcdefgh12345678@x.example", "abcdefgh12345678"),
        ("curl -u sam:hunter2 https://x.example", "hunter2"),
        ("curl -s \\\n  --user 'sam:hunter2' x", "hunter2"),
        ("curl -H 'Authorization: Bearer abcd-1234' x", "abcd-1234"),
        ('curl -H "X-Api-Key: abcd-1234" x', "abcd-1234"),
        ("curl -H 'Authorization: abcd-1234' x", "abcd-1234"),
        ("requests.get(u, headers={'authorization': 'Basic c2FtOnB3'})", "c2FtOnB3"),
        ("curl -d '<db><password>hunter2</password></db>' x", "hunter2"),
        ("export DB_PASSWORD=hunter2", "hunter2"),
        ("mysql --password=hunter2 shop", "hunter2"),
        ("(export TOKEN=abcd1234)", "abcd1234"),
        ('docker run -e "DB_PASS=hunter2" db', "hunter2"),
        ("export DB_TOKEN='my old key'", "my old key"),
        ("connect(password='it\\'s-me!')", "it\\'s-me!"),
        ('const apiKey = "k3y-k3y"', "k3y-k3y"),
        ("f({user: 'a', pass: 'hunter2'})", "hunter2"),
        ("npm_config__auth=c2FtOnB3 npm i", "c2FtOnB3"),
        ("client-secret: abcd1234", "abcd1234"),
        ("ALTER ROLE sam LOGIN PASSWORD 'k3y-k3y';", "k3y-k3y"),
        ("CREATE USER sam IDENTIFIED BY 'k3y-k3y'", "k3y-k3y"),
        ("ALTER USER sam IDENTIFIED WITH sha256_hash BY 'k3y-k3y'", "k3y-k3y"),
        ("PASSWORD='pa$word'", "pa$word"),
        (f"login ghp_{_K}", f"ghp_{_K}"),
        (f"deploy --with sk-live-{_K}", f"sk-live-{_K}"),
        (f"echo eyJ{_K}.{_K}.k3y", f"eyJ{_K}.{_K}.k3y"),
        ("aws configure set x AKIAABCDEFGH12345678", "AKIAABCDEFGH12345678"),
    ],
)
def test_a_summary_with_a_key_of_the_code_is_known(code, key):
    assert repeats_a_key(f"It signs in with {key}.", code)
    assert not repeats_a_key("It signs in to the shop.", code)


@pytest.mark.parametrize(
    "code, word",
    [
        ("connect(password=password, token=get_token())", "password"),
        ("PASSWORD=$(cat old)", "cat old"),
        ('TOKEN="$OLD_TOKEN"', "$OLD_TOKEN"),
        ('const token = "{{ token }}", secret = "<your-secret>"', "your-secret"),
        ("id-token: write\npersist-token: false", "write"),
        ("echo 'PASS: login works'", "login works"),
        ("max_tokens = 4096", "4096"),
        ("SELECT password FROM users WHERE name = 'sammy'", "sammy"),
        ("curl https://x.example:443/a@b", "443"),
        ("git clone https://sam@x.example/a.git", "sam"),
        ("import sk_remove_all_of_the_old_files_2", "sk_remove_all_of_the_old_files_2"),
        (f"tools/sk-{_K} --force", f"sk-{_K}"),
    ],
)
def test_what_is_no_key_can_be_named(code, word):
    assert not repeats_a_key(f"It uses {word}.", code)


@pytest.mark.parametrize(
    "said, repeats",
    [
        ("The password is now horse-battery.", True),
        ("The password is now correct horse-battery staple.", True),
        # Parts of it that are too short to tell, or a part of another word.
        ("It opens box a7.", False),
        ("It is about correctness.", False),
    ],
)
def test_a_word_of_a_key_is_as_good_as_all_of_it(said, repeats):
    code = "./reset.sh --password 'x' --token='correct horse-battery  staple a7'"

    assert repeats_a_key(said, code) is repeats


@pytest.mark.parametrize("after_it", ["", " ./x.sh; b --token=k3y-k3y", "\n"])
def test_a_key_is_found_whole_wherever_it_stands(after_it):
    code = f"a --token=aB7:cD8{after_it}"

    assert repeats_a_key("It signs in with aB7:cD8.", code)
    assert not repeats_a_key("It signs in with aB7.", code)


@pytest.mark.parametrize(
    "code",
    [
        "./hunter2 --password=hunter2",
        "./a.sh --password=hunter2; echo hunter2 done",
        # One that two ways of writing one find, which is there once more.
        "curl -u sam:hunter2 https://sam:hunter2@x.example/hunter2",
    ],
)
def test_one_that_stands_for_something_else_too_is_a_word_like_any_other(code):
    assert not repeats_a_key("It starts hunter2.", code)


@pytest.mark.parametrize(
    "text, has_one",
    [
        ("Sets the password: example-pass for the account.", True),
        (f"Uses the key ghp_{_K} to sign in.", True),
        ("Sends it to https://sam:k3y@x.example.", True),
        ("Resets the password of 40 accounts and sends each a new token.", False),
        ("The old password can't be brought back.", False),
    ],
)
def test_a_sentence_with_one_in_it_is_known(text, has_one):
    assert has_a_key(text) is has_one


@pytest.mark.parametrize(
    "code",
    [
        "token=" * 10_000,
        "token='" * 10_000,
        "token: " * 10_000,
        "token = " + "a" * 60_000,
        "token = '" + "a" * 60_000,
        "token = " + "a," * 30_000,
        "token=abcd " * 5_000,
        "<token>" * 9_000,
        ("token" + " " * 200) * 300,
        "token" + " " * 60_000 + "=" + " " * 60_000,
        "a.b-c" * 12_000,
        "curl " * 12_000,
        "://a:" * 12_000,
        "identified " * 6_000,
    ],
    ids=(
        "signs single colons word quote commas many tags columns gap names requests"
        " addresses users"
    ).split(),
)
def test_a_long_text_takes_no_time(code):
    started = time.thread_time()

    repeats_a_key("It sets abcd.", code)

    assert time.thread_time() - started < 5
