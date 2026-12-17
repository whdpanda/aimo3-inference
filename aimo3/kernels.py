"""Persistent Python workers. Only run these in a disposable, isolated environment."""

import queue
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress

_PRELUDE = """%reset -f
import math, itertools, collections, numpy, sympy, mpmath
mpmath.mp.dps = 64
"""


class PythonWorker:
    def __init__(self, timeout: float):
        from jupyter_client import KernelManager

        self.timeout = timeout
        self.manager = KernelManager(kernel_name="python3")
        self.client = None
        try:
            self.manager.start_kernel()
            self.client = self.manager.blocking_client()
            self.client.start_channels()
            self.client.wait_for_ready(timeout=max(timeout, 30))
            self.reset()
        except BaseException:
            self.close()
            raise

    def evaluate(self, code: str) -> tuple[str, bool]:
        ticket = self.client.execute(code, allow_stdin=False, store_history=False)
        due = time.monotonic() + self.timeout
        output = []
        error = False
        while True:
            left = due - time.monotonic()
            if left <= 0:
                self.manager.interrupt_kernel()
                return "TimeoutError: Python time limit reached", True
            try:
                event = self.client.get_iopub_msg(timeout=min(left, 0.5))
            except queue.Empty:
                continue
            if event.get("parent_header", {}).get("msg_id") != ticket:
                continue
            body = event["content"]
            kind = event["msg_type"]
            if kind == "status" and body.get("execution_state") == "idle":
                return "".join(output).strip() or "No output. Use print().", error
            if kind == "stream":
                output.append(body["text"])
            elif kind == "error":
                error = True
                output.append(f"{body['ename']}: {body['evalue']}")
            elif kind in ("display_data", "execute_result"):
                output.append(body["data"].get("text/plain", ""))

    def reset(self):
        summary, error = self.evaluate(_PRELUDE)
        if error:
            raise RuntimeError(summary)

    def close(self):
        if self.client is not None:
            with suppress(Exception):
                self.client.stop_channels()
        with suppress(Exception):
            self.manager.shutdown_kernel(now=True)


class PythonPool:
    """Keep a worker for every active trajectory. Clear its namespace on return."""

    def __init__(self, count: int, timeout: float, wait: float):
        self.count, self.timeout, self.wait = count, timeout, wait
        self.ready = queue.Queue()

    def __enter__(self):
        try:
            with ThreadPoolExecutor(max_workers=self.count) as pool:
                tasks = [pool.submit(self._add) for _ in range(self.count)]
                for task in tasks:
                    task.result()
        except BaseException:
            self.close()
            raise
        return self

    def _add(self):
        self.ready.put(PythonWorker(self.timeout))

    @contextmanager
    def borrow(self):
        worker = self.ready.get(timeout=self.wait)
        try:
            yield worker
        finally:
            try:
                worker.reset()
            except Exception:
                worker.close()
                self._add()
            else:
                self.ready.put(worker)

    def close(self):
        while not self.ready.empty():
            self.ready.get_nowait().close()

    def __exit__(self, *_):
        self.close()
