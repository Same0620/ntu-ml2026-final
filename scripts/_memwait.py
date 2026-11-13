"""Wait until Windows has enough free commit (RAM + pagefile) before a heavy job starts.

    python scripts/_memwait.py 6      # block until >= 6 GB can be committed (polls every minute)

Exit code 0 when there is room, 1 after --max-hours without room. Used by the long-running
experiment / mining jobs so they don't crash (or crash other programs) on a full machine.
"""
import argparse
import ctypes
import sys
import time


def free_commit_gb():
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    s = MEMORYSTATUSEX()
    s.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.ullAvailPageFile / 2 ** 30       # "page file" here = the system commit limit left


def wait(gb, max_hours=12.0, quiet=False):
    t0 = time.time()
    while free_commit_gb() < gb:
        if time.time() - t0 > max_hours * 3600:
            return False
        if not quiet:
            print(f"waiting for memory: {free_commit_gb():.1f} GB free commit < {gb} GB", flush=True)
        time.sleep(60)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("gb", type=float)
    ap.add_argument("--max-hours", type=float, default=12.0)
    a = ap.parse_args()
    print(f"free commit now {free_commit_gb():.1f} GB")
    sys.exit(0 if wait(a.gb, a.max_hours) else 1)
