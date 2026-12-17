"""Launch a single-GPU vLLM service bound to loopback and manage its lifetime."""

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from .config import Settings
from .generation import Generate, HarmonyChat
from .kernels import PythonPool
from .solver import Solver


def server_command(model: Path, cfg: Settings, port: int):
    options = {
        "model": model,
        "served-model-name": cfg.model_name,
        "host": "127.0.0.1",
        "port": port,
        "tensor-parallel-size": 1,
        "seed": cfg.seed,
        "dtype": "auto",
        "max-model-len": cfg.context,
        "max-num-seqs": cfg.max_sequences,
        "gpu-memory-utilization": cfg.memory_fraction,
        "kv-cache-dtype": cfg.kv_cache,
        "stream-interval": cfg.stream_interval,
    }
    args = [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
    for key, value in options.items():
        args.extend([f"--{key}", str(value)])
    return args + [
        "--async-scheduling",
        "--enable-prefix-caching",
        "--disable-log-stats",
    ]


def warm_weights(model: Path, threads: int):
    def read_shard(path):
        with path.open("rb") as shard:
            while shard.read(8 * 1024 * 1024):
                pass

    with ThreadPoolExecutor(max_workers=threads) as executor:
        list(executor.map(read_shard, model.rglob("*.safetensors")))


def wait_until_ready(process, api, cfg: Settings):
    due = time.monotonic() + cfg.startup_seconds
    while time.monotonic() < due:
        if process.poll() is not None:
            raise RuntimeError("vLLM stopped during startup. See vllm_server.log")
        try:
            models = api.with_options(timeout=2).models.list()
            if any(model.id == cfg.model_name for model in models.data):
                return
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError("vLLM startup timed out. See vllm_server.log")


@contextmanager
def start_solver(model: Path, cfg: Settings, port: int = 8000):
    from openai import OpenAI
    from transformers import set_seed

    set_seed(cfg.seed)
    chat = HarmonyChat()
    warm_weights(model, cfg.kernels)
    endpoint = f"http://127.0.0.1:{port}/v1"
    with (
        OpenAI(base_url=endpoint, api_key="local", max_retries=0) as api,
        open("vllm_server.log", "w", encoding="utf-8") as log,
    ):
        process = subprocess.Popen(
            server_command(model, cfg, port), stdout=log, stderr=subprocess.STDOUT
        )
        try:
            wait_until_ready(process, api, cfg)
            with PythonPool(
                cfg.kernels, cfg.python_seconds, cfg.acquire_seconds
            ) as workers:
                yield Solver(Generate(cfg, chat, api, workers), cfg)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
