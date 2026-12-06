import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    if os.environ.get("GITHUB_ACTIONS") != "true" or sys.platform != "linux":
        raise RuntimeError("Run this diagnostic only on GitHub-hosted Linux")
    output = Path(os.environ["RUNNER_TEMP"]) / "appliance-startup-cpu"
    output.mkdir(exist_ok=True)
    platform = os.environ["SMOKE_PLATFORM"].replace("/", "-")
    prefix = (
        f"autogpt-single-smoke-{os.environ['GITHUB_RUN_ID']}-"
        f"{os.environ['GITHUB_RUN_ATTEMPT']}-{platform}-"
    )
    profiles = []
    seen = set()
    observed = {}
    (output / "summary.json").write_text("[]\n")
    samplers = []
    logs = []
    smoke = subprocess.Popen(
        ["bash", ".github/scripts/platform-single-container-smoke.sh"]
    )
    try:
        while smoke.poll() is None:
            names = subprocess.run(
                [
                    "docker",
                    "ps",
                    "--format",
                    "{{.Names}}",
                    "--filter",
                    f"name={prefix}",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=15,
            ).stdout.splitlines()
            for name in names:
                if not name.startswith(prefix) or name.endswith("-negative"):
                    continue
                state = subprocess.run(
                    ["docker", "inspect", "--format", "{{json .State}}", name],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if state.returncode:
                    continue
                root_pid = json.loads(state.stdout)["Pid"]
                if root_pid <= 0:
                    continue
                try:
                    children = (
                        Path(f"/proc/{root_pid}/task/{root_pid}/children")
                        .read_text()
                        .split()
                    )
                    candidates = [root_pid, *(int(child) for child in children)]
                    processes = {
                        pid: Path(f"/proc/{pid}/comm").read_text().strip()
                        for pid in candidates
                    }
                except FileNotFoundError:
                    continue
                observed[root_pid] = processes
                (output / "observed-processes.json").write_text(
                    json.dumps(observed, indent=2)
                )
                supervisors = [
                    pid for pid, name in processes.items() if name == "supervisord"
                ]
                if not supervisors:
                    continue
                if len(supervisors) != 1:
                    raise RuntimeError("Container has more than one supervisor")
                pid = supervisors[0]
                if pid in seen:
                    continue
                seen.add(pid)
                label = f"boot-{len(seen)}"
                log = (output / f"{label}.log").open("w")
                logs.append(log)
                sampler = subprocess.Popen(
                    [
                        "sudo",
                        os.environ["PYSPY_BIN"],
                        "record",
                        "--subprocesses",
                        "--nonblocking",
                        "--rate",
                        "25",
                        "--duration",
                        "480",
                        "--format",
                        "speedscope",
                        "--output",
                        str(output / f"{label}.json"),
                        "--pid",
                        str(pid),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                samplers.append(sampler)
                profiles.append({"label": label, "pid": pid, "started": time.time()})
                (output / "summary.json").write_text(json.dumps(profiles, indent=2))
            time.sleep(1)
    finally:
        if smoke.poll() is None:
            smoke.terminate()
            smoke.wait(timeout=60)
        for sampler in samplers:
            if sampler.poll() is None:
                subprocess.run(
                    ["sudo", "kill", "-INT", "--", f"-{sampler.pid}"],
                    check=False,
                    timeout=10,
                )
            try:
                sampler.wait(timeout=20)
            except subprocess.TimeoutExpired:
                subprocess.run(
                    ["sudo", "kill", "-TERM", "--", f"-{sampler.pid}"],
                    check=False,
                    timeout=10,
                )
                sampler.wait(timeout=10)
        for log in logs:
            log.close()
    if smoke.returncode == 0:
        if len(profiles) != 3:
            raise RuntimeError(f"Expected three profiled boots, got {len(profiles)}")
        for profile in profiles:
            data = json.loads((output / f"{profile['label']}.json").read_text())
            if not data["profiles"] or not data["shared"]["frames"]:
                raise RuntimeError(f"Empty profile: {profile['label']}")
    return smoke.returncode


if __name__ == "__main__":
    sys.exit(main())
