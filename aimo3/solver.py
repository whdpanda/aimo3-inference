"""Schedule independent attempts under one deadline and aggregate in completion order."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import Settings
from .selection import Attempt, Decision, choose, reached_quorum


class Solver:
    def __init__(self, attempt, settings: Settings, clock=time.monotonic):
        self.attempt = attempt
        self.settings = settings
        self.clock = clock
        self.start = clock()
        self.remaining = settings.problems

    def solve(self, problem: str) -> Decision:
        now = self.clock()
        cutoff = now + self.settings.budget(self.remaining, now - self.start)
        cancel = threading.Event()
        finished = []
        quorum = False
        with ThreadPoolExecutor(max_workers=self.settings.attempts) as pool:
            tasks = {
                pool.submit(self.attempt, problem, i, cutoff, cancel): i
                for i in range(self.settings.attempts)
            }
            try:
                for task in as_completed(tasks):
                    try:
                        result = task.result()
                    except Exception as exc:
                        result = Attempt(
                            tasks[task] + 1, None, failure=type(exc).__name__
                        )
                    finished.append(result)
                    quorum = reached_quorum(finished, self.settings.stop_votes)
                    if quorum or self.clock() >= cutoff:
                        break
            finally:
                cancel.set()
                for task in tasks:
                    task.cancel()
        self.remaining = max(0, self.remaining - 1)
        return choose(finished, quorum)
