"""Optional local integration check using one real Jupyter worker."""

import asyncio
import sys

from aimo3.kernels import PythonPool


def main():
    # Use a selector for pyzmq in this Windows test process.
    if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    with PythonPool(count=1, timeout=15, wait=3) as pool:
        with pool.borrow() as kernel:
            kernel.evaluate("x = 6")
            result, failed = kernel.evaluate("print(sympy.factorial(x))")
            if failed or result != "720":
                raise RuntimeError("Expected the worker to compute 6! = 720")
        with pool.borrow() as kernel:
            result, failed = kernel.evaluate("print(x)")
            if not failed or "NameError" not in result:
                raise RuntimeError("The previous worker namespace persisted")
    print("Verified arithmetic, state reset and worker shutdown.")


if __name__ == "__main__":
    main()
