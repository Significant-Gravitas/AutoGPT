import argparse
import faulthandler
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import httpx
from openai import OpenAI

MODULES = (
    "prisma",
    "backend.batch_executor",
    "backend.scheduler",
    "backend.cli.publish_skills_catalog",
)
IMPORT_PROBE = """
import faulthandler, importlib, json, sys, time
faulthandler.dump_traceback_later(45, repeat=True)
wall = time.perf_counter()
cpu = time.process_time()
module = importlib.import_module(sys.argv[1])
print("IMPORT_RESULT=" + json.dumps({
    "module": sys.argv[1],
    "wall_seconds": time.perf_counter() - wall,
    "cpu_seconds": time.process_time() - cpu,
    "source": module.__file__,
}))
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--streaming-only", action="store_true")
    args = parser.parse_args()
    if args.streaming_only:
        faulthandler.dump_traceback_later(45, repeat=True)
        check_streaming_decoder()
        print("Streaming response decoded", flush=True)
        return
    if args.output is None:
        parser.error("--output is required for the complete probe")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cpu_info": Path("/proc/cpuinfo").read_text(),
        "source_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "lock_sha256": hashlib.sha256(Path("poetry.lock").read_bytes()).hexdigest(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "openai",
                "youtube-transcript-api",
                "prisma",
                "pydantic",
                "protobuf",
                "grpcio-status",
                "rpds-py",
            )
        },
        "sdk_streaming": "pending",
        "imports": [],
    }
    destination = args.output / "results.json"
    destination.write_text(json.dumps(report, indent=2))
    print("Checking streaming-response decoder", flush=True)
    run_probe(
        [sys.executable, str(Path(__file__).resolve()), "--streaming-only"],
        args.output,
        "sdk-streaming",
        timeout=120,
    )
    report["sdk_streaming"] = "passed"
    destination.write_text(json.dumps(report, indent=2))
    for module in MODULES:
        for repeat in range(3):
            timing = measure_import(module, repeat, args.output)
            report["imports"].append(timing)
            destination.write_text(json.dumps(report, indent=2))
            print(json.dumps(timing), flush=True)


def check_streaming_decoder() -> None:
    event = {
        "type": "response.output_text.delta",
        "item_id": "item_probe",
        "output_index": 0,
        "content_index": 0,
        "sequence_number": 1,
        "delta": "decoded",
    }

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST" and request.url.path == "/v1/responses"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode(),
        )

    with OpenAI(
        api_key="ci-synthetic-key",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    ) as client:
        with client.responses.create(
            model="gpt-4.1-mini", input="probe", stream=True
        ) as stream:
            events = list(stream)
    assert len(events) == 1 and events[0].type == "response.output_text.delta"
    assert events[0].delta == "decoded"


def measure_import(module: str, repeat: int, output: Path) -> dict:
    print(f"Importing {module}, repeat {repeat}", flush=True)
    result = run_probe(
        [sys.executable, "-c", IMPORT_PROBE, module],
        output,
        f"{module}-{repeat}",
        timeout=180,
    )
    lines = [
        line for line in result.stdout.splitlines() if line.startswith("IMPORT_RESULT=")
    ]
    if len(lines) != 1:
        raise RuntimeError(f"{module} did not report a successful import")
    return {
        **json.loads(lines[0].removeprefix("IMPORT_RESULT=")),
        "repeat": repeat,
        "warmup": repeat == 0,
    }


def run_probe(command: list[str], output: Path, name: str, *, timeout: int):
    stdout = output / f"{name}.stdout.txt"
    stderr = output / f"{name}.stderr.txt"
    with stdout.open("w") as out, stderr.open("w") as err:
        result = subprocess.run(
            command, stdout=out, stderr=err, text=True, timeout=timeout, check=False
        )
    result.stdout = stdout.read_text()
    result.stderr = stderr.read_text()
    if result.returncode:
        raise RuntimeError(f"{name} failed with exit code {result.returncode}")
    return result


if __name__ == "__main__":
    main()
