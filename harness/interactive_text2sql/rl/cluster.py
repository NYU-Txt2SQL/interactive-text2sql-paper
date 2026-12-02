"""Start one Ray node per Slurm node for a distributed verl run."""

import argparse
import os
import re
import socket
import subprocess
import time
from pathlib import Path


def missing_environment(names):
    """Return missing names without returning any credential values."""
    return [name for name in names if not os.environ.get(name)]


def start(
    nodes: list[str],
    gpus: int,
    cpus: int,
    output: Path,
    timeout: int = 240,
    allocations: list[str] | None = None,
):
    import ray

    addresses = [socket.gethostbyname(node) for node in nodes]
    bypass = ",".join(["127.0.0.1", "localhost", *nodes, *addresses])
    os.environ.update(NO_PROXY=bypass, no_proxy=bypass)
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    address = f"{addresses[0]}:{port}"
    ray_bin = str(Path(os.sys.executable).with_name("ray"))
    processes = []
    deadline = time.monotonic() + timeout
    required_env = [
        key
        for key in (
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "USER_MODEL",
            "NO_PROXY",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "VLLM_CACHE_ROOT",
            "CUDA_CACHE_PATH",
        )
        if os.environ.get(key)
    ]
    compiler_path = os.pathsep.join(
        [
            str(Path(os.sys.executable).parent),
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
            "/usr/local/sbin",
            "/usr/sbin",
            "/sbin",
            os.environ.get("PATH", ""),
        ]
    )

    def node_command(index):
        return [
            "srun",
            "--overlap",
            "--export=ALL",
            "--nodes=1",
            "--ntasks=1",
            f"--nodelist={nodes[index]}",
            *([f"--jobid={allocations[index]}"] if allocations else []),
            "/usr/bin/env",
            "-u",
            "ROCR_VISIBLE_DEVICES",
            "-u",
            "HIP_VISIBLE_DEVICES",
            "-u",
            "VLLM_PORT",
            f"PATH={compiler_path}",
        ]

    # Triton calls gcc, which in turn searches PATH for as/ld. Slurm steps may
    # replace PATH even though the ray/python entry points use absolute paths.
    probe = (
        f"required_env = {required_env!r}\n"
        + """import os, pathlib, subprocess, sysconfig, tempfile
missing = [name for name in required_env if not os.environ.get(name)]
if missing:
    raise RuntimeError("Slurm did not forward environment variables: " + ", ".join(missing))
with tempfile.TemporaryDirectory() as folder:
    source = pathlib.Path(folder) / "probe.c"
    source.write_text("#include <Python.h>\\nint probe(void) { return 0; }\\n")
    subprocess.run(["/usr/bin/gcc", str(source), "-shared", "-fPIC",
                    "-I" + sysconfig.get_paths()["include"], "-L/lib64", "-l:libcuda.so.1",
                    "-o", str(pathlib.Path(folder) / "probe.so")], check=True)
print("Runtime environment and Python/CUDA launcher compiler ready")
"""
    )
    for index in range(len(nodes)):
        with (output / f"compiler-node-{index}.log").open("w") as log:
            subprocess.run(
                [*node_command(index), os.sys.executable, "-c", probe],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    def launch(index):
        options = (
            ["--head", f"--port={port}", "--include-dashboard=false"]
            if index == 0
            else [f"--address={address}"]
        )
        log = (output / f"ray-node-{index}.log").open("w")
        command = [
            *node_command(index),
            ray_bin,
            "start",
            *options,
            f"--node-ip-address={addresses[index]}",
            f"--num-gpus={gpus}",
            f"--num-cpus={cpus}",
            "--disable-usage-stats",
            "--block",
        ]
        processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        log.close()

    launch(0)
    while time.monotonic() < deadline:
        if processes[0].poll() is not None:
            raise RuntimeError(f"Ray head failed; inspect {output / 'ray-node-0.log'}")
        try:
            with socket.create_connection((addresses[0], port), timeout=1):
                break
        except OSError:
            time.sleep(1)
    else:
        raise TimeoutError("Ray head did not open its cluster port")
    for index in range(1, len(nodes)):
        launch(index)
    ray.init(address=address)
    try:
        while time.monotonic() < deadline:
            if any(process.poll() is not None for process in processes):
                raise RuntimeError("A Ray node exited; inspect ray-node-*.log")
            if sum(node["Alive"] for node in ray.nodes()) == len(nodes):
                if ray.cluster_resources().get("GPU", 0) >= gpus * len(nodes):
                    env_probe = ray.remote(num_cpus=0)(missing_environment)
                    missing = ray.get(
                        [
                            env_probe.options(resources={f"node:{ip}": 0.01}).remote(required_env)
                            for ip in addresses
                        ]
                    )
                    if any(missing):
                        raise RuntimeError(f"Ray workers lack required variables: {missing}")
                    (output / "ray_address").write_text(address)
                    (output / "no_proxy").write_text(bypass)
                    print(f"Ray ready: {len(nodes)} nodes, {gpus * len(nodes)} GPUs")
                    return
            time.sleep(1)
        raise TimeoutError("Ray workers did not register all GPUs")
    finally:
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--cpus", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", help="Comma-separated existing Slurm allocation IDs, head first")
    args = parser.parse_args()
    allocations = None
    if args.jobs:
        nodes, allocations = [], []
        for job in args.jobs.split(","):
            if not job.isdigit():
                raise ValueError("Slurm allocation IDs must be numeric")
            info = subprocess.check_output(["scontrol", "show", "job", "-o", job], text=True)
            owner = re.search(r"UserId=\S+\((\d+)\)", info)
            if not owner or int(owner[1]) != os.getuid() or "JobState=RUNNING" not in info:
                raise ValueError(f"Allocation {job} must be running and owned by this user")
            host_list = re.search(r"(?:^|\s)NodeList=(\S+)", info)
            if not host_list:
                raise ValueError(f"Allocation {job} has no nodes")
            hosts = subprocess.check_output(
                ["scontrol", "show", "hostnames", host_list[1]], text=True
            ).splitlines()
            nodes.extend(hosts)
            allocations.extend([job] * len(hosts))
        if nodes[0] != socket.gethostname().split(".")[0]:
            raise ValueError("Start the launcher on the first allocation's first node")
        if len(set(nodes)) != len(nodes):
            raise ValueError("Allocations must use distinct nodes")
    else:
        if not os.getenv("SLURM_JOB_NODELIST"):
            raise ValueError("Multi-node training requires a Slurm allocation")
        nodes = subprocess.check_output(
            ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True
        ).splitlines()
    if len(nodes) != args.nodes:
        raise ValueError(f"Requested {args.nodes} nodes but Slurm allocated {len(nodes)}")
    start(nodes, args.gpus, args.cpus, args.output, allocations=allocations)


if __name__ == "__main__":
    main()
