import os
import subprocess
import sys

import spp_apart

DIES = """
import os, sys, time, spp_apart, spp_graph
spp_apart.how_many = lambda: 2
with spp_apart.apart.used(64):
    print(*sorted({spp_apart.apart.run(i, os.getpid) for i in range(4)}), flush=True)
    os._exit(0)
"""


def lives(pid):
    if os.name == "nt":
        return str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, errors="replace").stdout
    return subprocess.run(["kill", "-0", str(pid)], capture_output=True).returncode == 0


if __name__ == "__main__":
    assert 1 <= spp_apart.cores() <= os.cpu_count() and (spp_apart.free_memory() or 1 << 30) > 1 << 20
    spp_apart.free_memory = lambda: 2 * spp_apart.ROOM
    assert spp_apart.how_many() <= 2
    spp_apart.free_memory = lambda: 0
    apart = spp_apart.Apart()
    with apart.used(64):  # no room: here, as for a few images
        assert not apart.pools and apart.run(5, os.getpid) == os.getpid()

    spp_apart.how_many = lambda: 2
    with apart.used(spp_apart.FEW - 1):
        assert not apart.pools
    with apart.used(64):
        pids = [apart.run(i, os.getpid) for i in range(4)]
        assert pids[:2] == pids[2:] and len({*pids, os.getpid()}) == 3 and apart.run(1, divmod, 7, 3) == (2, 1)
        try:
            apart.run(0, int, "x")
        except ValueError:
            pass
        else:
            raise AssertionError("an error of the function is not told")
    assert apart.run(0, os.getpid) == os.getpid()
    with apart.used(64):  # a process that ends does not stop the work
        apart.pools[0].submit(os._exit, 1)
        assert apart.run(0, divmod, 7, 3) == (2, 1) and apart.is_broken
    apart.stop()

    # The processes end with the program that started them, even when it is stopped at once
    left = [int(pid) for pid in subprocess.run([sys.executable, "-c", DIES], capture_output=True, text=True, check=True).stdout.split()]
    for _ in range(50):
        if not any(map(lives, left)):
            break
        subprocess.run([sys.executable, "-c", "import time; time.sleep(0.2)"])
    assert len(left) == 2 and not any(map(lives, left))
    print("ok")
