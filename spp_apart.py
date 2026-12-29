"""Computes in other processes, for the many images of a brush: Python only lets one thread of a process run at a time, and these need it a lot."""

import ctypes
import multiprocessing
import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

from spp_stack import THREADS

FEW = 8  # images that take less time than starting the processes
MOST, ROOM = 16, 3 << 28  # processes, and the free memory asked for each: three times what they take
BLAS = "OPENBLAS_NUM_THREADS"


def begin(share):
    """In a new process: one thread, its share of the memory, and an end with the process that started it."""
    import spp_graph  # which imports this one

    for name, module in list(sys.modules.items()):
        if name.startswith("spp_") and hasattr(module, "THREADS"):
            module.THREADS = 1
    spp_graph.Memory.MOST //= share
    threading.Thread(target=lambda: (multiprocessing.parent_process().join(), os._exit(0)), daemon=True).start()


def cores():
    """How many cores this program may use, that the processes it starts are given too, like its priority."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    if os.name == "nt":
        mine, all_of_them = ctypes.c_size_t(), ctypes.c_size_t()
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        if kernel.GetProcessAffinityMask(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.byref(mine), ctypes.byref(all_of_them)) and mine.value:
            return bin(mine.value).count("1")
    return os.cpu_count() or 1


def free_memory():
    """In bytes, or None when the system does not tell."""
    if os.name == "nt":
        status = (ctypes.c_uint64 * 8)(64)  # MEMORYSTATUSEX: its length, then the share in use, then the memory in all and what is free
        return status[2] if ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)) else None
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        return None


def how_many():
    """The processes that this computer has room for now."""
    free = free_memory()
    return min(THREADS, cores(), MOST, 4 if free is None else free // ROOM)


class Apart:
    def __init__(self):
        self.pools, self.uses, self.is_broken = [], 0, False

    @contextmanager
    def used(self, count):
        """While it lasts, `run` computes in other processes if there are enough images to draw."""
        processes = len(self.pools) or (how_many() if count >= FEW and not self.is_broken else 0)
        is_worth_it = count >= (2 if self.pools else FEW) and processes > 1
        if is_worth_it and not self.pools:
            self.start(processes)
        self.uses += is_worth_it
        try:
            yield
        finally:
            self.uses -= is_worth_it

    def start(self, count):
        # A new process would run the program that is running again, up to its `if __name__ == "__main__"`, which it does not need
        main = sys.modules["__main__"]
        kept = {name: main.__dict__.pop(name) for name in ("__file__", "__spec__") if name in main.__dict__}
        main.__spec__ = None
        threads = os.environ.get(BLAS)
        os.environ[BLAS] = "1"  # which they are given: numpy reserves memory for each of its threads, 700 MB for 16
        try:
            context = multiprocessing.get_context("spawn")
            self.pools = [ProcessPoolExecutor(1, context, begin, (count,)) for _ in range(count)]
            for pool in self.pools:
                pool.submit(int)  # which starts its process
        except (OSError, RuntimeError):
            self.stop()
            self.is_broken = True
        finally:
            main.__dict__.update(kept)
            if threads is None:
                del os.environ[BLAS]
            else:
                os.environ[BLAS] = threads

    def run(self, which, function, *arguments):
        """function(*arguments), in the same process for the same number `which`: it may find there what it kept."""
        if self.uses and self.pools:
            try:
                return self.pools[which % len(self.pools)].submit(function, *arguments).result()
            except (OSError, RuntimeError):  # BrokenProcessPool is one
                self.is_broken, self.uses = True, 0
        return function(*arguments)

    def stop(self):
        pools, self.pools = self.pools, []
        for pool in pools:
            pool.shutdown(wait=False, cancel_futures=True)


apart = Apart()
