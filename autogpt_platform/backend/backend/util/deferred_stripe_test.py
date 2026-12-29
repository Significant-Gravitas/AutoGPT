import os
import subprocess
import sys
from pathlib import Path

import pytest

import backend

BACKEND_ROOT = Path(backend.__file__).resolve().parents[1]
FAKE_STRIPE = "http://fake-stripe.invalid"
# The SDK loads its classes lazily, so no submodule tells whether it has loaded.
LOADED = "type(sys.modules['stripe']).__name__ != '_DeferredStripe'"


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


def test_a_fresh_import_waits_until_the_sdk_is_configured():
    run_in_fresh_process(
        "import sys, threading, time\n"
        "import backend, stripe\n"
        "import backend.util.deferred_stripe as deferred\n"
        "started = threading.Event()\n"
        "release = threading.Event()\n"
        "real_configure = deferred._configure\n"
        "def paused(sdk, configuration):\n"
        "    started.set()\n"
        "    release.wait()\n"
        "    real_configure(sdk, configuration)\n"
        "deferred._configure = paused\n"
        "seen = {}\n"
        "def first():\n"
        "    stripe.Customer\n"
        "def second():\n"
        "    started.wait(5)\n"
        "    import stripe as fresh\n"
        "    seen['key'] = fresh.api_key\n"
        "    seen['base'] = fresh.api_base\n"
        "t1 = threading.Thread(target=first)\n"
        "t2 = threading.Thread(target=second)\n"
        "try:\n"
        "    t1.start(); t2.start()\n"
        "    assert started.wait(5)\n"
        "    time.sleep(0.05)\n"
        "    assert t2.is_alive()\n"
        "finally:\n"
        "    release.set()\n"
        "t1.join(5); t2.join(5)\n"
        "assert not t1.is_alive() and not t2.is_alive()\n"
        "assert seen['key'] == 'sk_test_fake'\n"
        f"assert seen['base'] == {FAKE_STRIPE!r}\n"
    )


def test_a_submodule_import_racing_the_first_use_does_not_hang():
    run_in_fresh_process(
        "import threading, time\n"
        "import backend, stripe\n"
        "import backend.util.deferred_stripe as deferred\n"
        "real_configuration = deferred._configuration\n"
        "def slow():\n"
        "    time.sleep(0.2)\n"
        "    return real_configuration()\n"
        "deferred._configuration = slow\n"
        "errors = []\n"
        "def first():\n"
        "    try:\n"
        "        stripe.Customer\n"
        "    except Exception as exc:\n"
        "        errors.append(exc)\n"
        "def second():\n"
        "    try:\n"
        "        from stripe.checkout import Session\n"
        "        assert Session is not None\n"
        "    except Exception as exc:\n"
        "        errors.append(exc)\n"
        "t1 = threading.Thread(target=first)\n"
        "t2 = threading.Thread(target=second)\n"
        "t1.start(); t2.start()\n"
        "t1.join(5); t2.join(5)\n"
        "assert not t1.is_alive() and not t2.is_alive(), 'deadlock'\n"
        "assert not errors, errors\n"
        "assert stripe.api_key == 'sk_test_fake'\n"
        f"assert stripe.api_base == {FAKE_STRIPE!r}\n"
    )


def test_encoding_values_does_not_load_the_sdk():
    run_in_fresh_process(
        "import sys\n"
        "from backend.util.json import to_dict\n"
        "assert to_dict({'a': 1}) == {'a': 1}\n"
        f"assert not {LOADED}\n"
    )


def test_encoding_values_while_the_sdk_is_loading_does_not_fail():
    run_in_fresh_process(
        "import sys, threading\n"
        "import backend, stripe\n"
        "import backend.util.deferred_stripe as deferred\n"
        "from backend.util.json import to_dict\n"
        "started = threading.Event()\n"
        "release = threading.Event()\n"
        "real_exec = deferred._ConfiguringLoader.exec_module\n"
        "def paused(loader, module):\n"
        "    started.set()\n"
        "    release.wait()\n"
        "    real_exec(loader, module)\n"
        "deferred._ConfiguringLoader.exec_module = paused\n"
        "loading = threading.Thread(target=lambda: stripe.Customer)\n"
        "loading.start()\n"
        "try:\n"
        "    assert started.wait(30)\n"
        "    assert to_dict({'a': 1}) == {'a': 1}\n"
        "finally:\n"
        "    release.set()\n"
        "loading.join(30)\n"
        "payment = stripe.PaymentIntent.construct_from({'id': 'pi_1'}, 'sk_test_x')\n"
        "assert to_dict(payment) == {'id': 'pi_1'}\n"
    )


def test_the_first_use_configures_the_sdk_only_once():
    run_in_fresh_process(
        "import backend, stripe\n"
        "import backend.util.deferred_stripe as deferred\n"
        "calls = []\n"
        "real_configure = deferred._configure\n"
        "def counted(sdk, configuration):\n"
        "    calls.append(configuration)\n"
        "    real_configure(sdk, configuration)\n"
        "deferred._configure = counted\n"
        "stripe.Customer\n"
        "assert len(calls) == 1, len(calls)\n"
    )
