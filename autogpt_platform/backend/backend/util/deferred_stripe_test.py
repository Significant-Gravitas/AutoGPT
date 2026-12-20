import os
import subprocess
import sys
from pathlib import Path

import pytest

import backend

BACKEND_ROOT = Path(backend.__file__).resolve().parents[1]
FAKE_STRIPE = "http://fake-stripe.invalid"
LOADED = "'stripe._stripe_client' in sys.modules"


def run_in_fresh_process(code: str, api_key: str = "sk_test_fake") -> None:
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=BACKEND_ROOT,
        env={**os.environ, "STRIPE_API_KEY": api_key, "STRIPE_API_BASE": FAKE_STRIPE},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "service",
    [
        "backend.api.ws_api",
        "backend.notifications.notifications",
        "backend.executor.scheduler",
        "backend.executor.manager",
        "backend.copilot.executor.manager",
        "backend.api.rest_api",
    ],
)
def test_a_service_starts_without_the_stripe_sdk(service: str):
    run_in_fresh_process(f"import sys\nimport {service}\nassert not {LOADED}\n")


@pytest.mark.parametrize(
    "first_use",
    [
        "import backend, stripe; stripe.Customer",
        "import backend; from stripe import Customer",
        "import backend; from stripe.checkout import Session",
        "import backend, stripe; issubclass(stripe.CardError, stripe.StripeError)",
        "import stripe; stripe.Customer; import backend",
    ],
)
def test_the_first_use_sets_the_key_and_base_url(first_use: str):
    run_in_fresh_process(
        f"import sys\n{first_use}\n"
        "sdk = sys.modules['stripe']\n"
        f"assert {LOADED}\n"
        "assert sdk.api_key == 'sk_test_fake'\n"
        f"assert sdk.api_base == {FAKE_STRIPE!r}\n"
    )


def test_a_live_key_keeps_stripes_own_base_url():
    run_in_fresh_process(
        "import backend, stripe\nassert stripe.api_base == 'https://api.stripe.com'\n",
        api_key="sk_live_fake",
    )


def test_modules_that_imported_it_early_share_the_one_sdk():
    run_in_fresh_process(
        "import sys\n"
        "from concurrent.futures import ThreadPoolExecutor\n"
        "import backend, stripe\n"
        "early = stripe\n"
        "with ThreadPoolExecutor(8) as pool:\n"
        "    seen = set(pool.map(lambda _: early.Customer, range(64)))\n"
        "import stripe\n"
        "assert stripe is sys.modules['stripe'] is not early\n"
        "assert seen == {stripe.Customer}\n"
        "early.api_key = 'sk_test_other'\n"
        "assert stripe.api_key == 'sk_test_other'\n"
    )


def test_an_sdk_loaded_before_the_package_is_set_up_at_once_and_only_once():
    run_in_fresh_process(
        "import sys\n"
        "import stripe as early\n"
        "import backend\n"
        "ours = {name for name in sys.modules if name.startswith('backend.')}\n"
        "assert not {name for name in ours if not name.startswith('backend.util')}\n"
        "assert early.api_key == 'sk_test_fake'\n"
        "early.api_key = 'sk_test_other'\n"
        "import stripe\n"
        "stripe.Customer\n"
        "assert stripe is early\n"
        "assert early.api_key == 'sk_test_other'\n"
    )


def test_an_sdk_another_thread_is_still_importing_keeps_the_key_and_base_url():
    run_in_fresh_process(
        "import sys, threading, time\n"
        "import backend.util.settings\n"
        "from backend.util.deferred_stripe import defer_stripe\n"
        "del sys.modules['stripe']\n"
        "other = threading.Thread(target=__import__, args=('stripe',))\n"
        "other.start()\n"
        "while 'stripe' not in sys.modules:\n"
        "    time.sleep(0)\n"
        "defer_stripe()\n"
        "other.join()\n"
        "sdk = sys.modules['stripe']\n"
        "assert sdk.api_key == 'sk_test_fake'\n"
        f"assert sdk.api_base == {FAKE_STRIPE!r}\n"
    )


def test_looking_over_loaded_modules_does_not_load_the_sdk():
    run_in_fresh_process(
        "import importlib.util, inspect, sys\n"
        "import backend\n"
        "inspect.getmodule(inspect.currentframe())\n"
        "[hasattr(module, '__file__') for module in list(sys.modules.values())]\n"
        "assert importlib.util.find_spec('stripe') is not None\n"
        f"assert not {LOADED}\n"
    )
