import argparse
import importlib.util
import json
import os
import ssl
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


def main() -> None:
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("Run this benchmark in hosted CI")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    candidate = Path("autogpt_platform/single-container/probe.py")
    baseline = args.output / "baseline_probe.py"
    baseline.write_bytes(
        subprocess.check_output(
            [
                "git",
                "show",
                f"5588b7eff67b64ad1e879dee7d5d3036e2020108:{candidate.as_posix()}",
            ]
        )
    )
    spec = importlib.util.spec_from_file_location(
        "probe_tests", candidate.parent / "tests/test_probe.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fixture = module.HttpBatchTest()
    fixture.setUp()
    env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost"}
    env.pop("SSL_CERT_FILE", None)
    env.pop("SSL_CERT_DIR", None)
    results = []
    checks = []

    def run(source: Path, urls: list[str], expected: int, **environment: str):
        started = time.perf_counter()
        completed = subprocess.run(
            [sys.executable, str(source), "http", "--timeout", "5", *urls],
            env={**env, **environment},
            capture_output=True,
            text=True,
            timeout=30,
        )
        elapsed = time.perf_counter() - started
        if completed.returncode != expected:
            raise RuntimeError(f"Unexpected probe result: {completed.stderr}")
        return elapsed

    try:
        paths = [f"/service/{index}" for index in range(12)] + ["/redirect"]
        urls = [fixture.url + path for path in paths]
        for index, variant in enumerate(
            ["baseline", "candidate", "candidate", "baseline"] * 3
        ):
            fixture.requests.clear()
            elapsed = run(baseline if variant == "baseline" else candidate, urls, 0)
            assert sorted(fixture.requests) == sorted(
                (path, "autogpt-healthcheck") for path in [*paths, "/healthy"]
            )
            results.append({"sample": index, "variant": variant, "seconds": elapsed})
        for source in (baseline, candidate):
            run(source, [fixture.url + "/one", fixture.url + "/unhealthy"], 1)
            checks.append({"source": source.name, "non_2xx_rejected": True})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cert, key = root / "cert.pem", root / "key.pem"
            subprocess.run(
                [
                    "openssl",
                    "req",
                    "-x509",
                    "-newkey",
                    "rsa:2048",
                    "-nodes",
                    "-days",
                    "1",
                    "-keyout",
                    str(key),
                    "-out",
                    str(cert),
                    "-subj",
                    "/CN=127.0.0.1",
                    "-addext",
                    "subjectAltName=IP:127.0.0.1",
                ],
                check=True,
                capture_output=True,
            )
            server = type(fixture.server)(
                ("127.0.0.1", 0), fixture.server.RequestHandlerClass
            )
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(cert, key)
            server.socket = context.wrap_socket(server.socket, server_side=True)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                secure = f"https://127.0.0.1:{server.server_port}/healthy"
                wrong_host = f"https://localhost:{server.server_port}/healthy"
                for source in (baseline, candidate):
                    run(source, [secure], 1)
                    run(source, [secure], 0, SSL_CERT_FILE=str(cert))
                    run(source, [wrong_host], 1, SSL_CERT_FILE=str(cert))
                    checks.append(
                        {
                            "source": source.name,
                            "untrusted_cert_rejected": True,
                            "trusted_cert_accepted": True,
                            "wrong_hostname_rejected": True,
                        }
                    )
            finally:
                server.shutdown()
                thread.join(5)
                server.server_close()
    finally:
        fixture.doCleanups()
    medians = {
        variant: statistics.median(
            row["seconds"] for row in results if row["variant"] == variant
        )
        for variant in ("baseline", "candidate")
    }
    summary = {
        "python": sys.version,
        "samples": results,
        "checks": checks,
        "medians": medians,
        "speedup_percent": 100 * (1 - medians["candidate"] / medians["baseline"]),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
