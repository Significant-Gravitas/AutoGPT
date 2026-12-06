import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


def probe(fail: bool) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "compose.resolved.yml"
        output = source.with_name("compose.runtime.yml")
        config = {
            "name": f"ci-migration-proof-{os.getpid()}-{'fail' if fail else 'pass'}",
            "volumes": {"state": {}},
            "services": {
                "db": {
                    "image": "alpine:3.22",
                    "command": ["sleep", "120"],
                    "healthcheck": {
                        "test": ["CMD", "true"],
                        "interval": "1s",
                        "timeout": "1s",
                        "retries": 5,
                    },
                },
                "migrate": {
                    "image": "alpine:3.22",
                    "command": [
                        "sh",
                        "-ec",
                        f"echo migration >> /state/runs; exit {7 if fail else 0}",
                    ],
                    "volumes": ["state:/state"],
                    "depends_on": {"db": {"condition": "service_healthy"}},
                },
                "api": {
                    "image": "alpine:3.22",
                    "command": ["sleep", "120"],
                    "volumes": ["state:/state"],
                    "depends_on": {
                        "migrate": {"condition": "service_completed_successfully"},
                        "db": {"condition": "service_healthy"},
                    },
                },
            },
        }
        source.write_text(yaml.safe_dump(config), encoding="utf-8")
        original = source.read_bytes()
        compose = ["docker", "compose", "-f", str(source)]
        try:
            subprocess.run([*compose, "up", "-d", "--wait", "db"], check=True)
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("complete_ci_migration.py")),
                    "--source",
                    str(source),
                    "--output",
                    str(output),
                ]
            )
            if source.read_bytes() != original:
                raise RuntimeError("The build configuration was modified")
            if fail:
                if result.returncode == 0 or output.exists():
                    raise RuntimeError("A failed migration permitted startup")
                if subprocess.check_output([*compose, "ps", "--all", "-q", "api"]):
                    raise RuntimeError(
                        "The application started after a failed migration"
                    )
                return {"scenario": "failed-migration", "blocked": True}
            if result.returncode != 0 or not output.is_file():
                raise RuntimeError("A successful migration did not permit startup")
            runtime = ["docker", "compose", "-f", str(output)]
            for _ in range(2):
                subprocess.run([*runtime, "up", "-d", "--wait"], check=True)
            count = subprocess.check_output(
                [*runtime, "exec", "-T", "api", "sh", "-c", "wc -l < /state/runs"],
                text=True,
            ).strip()
            if count != "1":
                raise RuntimeError(f"Expected one migration, observed {count}")
            return {
                "scenario": "successful-migration",
                "startup_count": 2,
                "migrations": 1,
            }
        finally:
            subprocess.run(
                [*compose, "down", "--volumes", "--remove-orphans"], check=True
            )


if __name__ == "__main__":
    if os.environ.get("GITHUB_ACTIONS") != "true" or sys.platform != "linux":
        raise RuntimeError("Run the container proof on GitHub-hosted Linux only")
    results = [probe(False), probe(True)]
    Path(os.environ["RUNNER_TEMP"], "migration-proof.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps(results))
