"""Print the memory and core clock of every GPU over time. Windows only, read-only, nothing to install.

    python scripts/gpu_clocks.py [seconds] [interval]

It asks the graphics kernel for the numbers Task Manager uses. A GPU that is switched off reports zeros.
"""

import ctypes
import sys
import time
from ctypes import wintypes


class AdapterInfo(ctypes.Structure):
    _fields_ = [("handle", wintypes.UINT), ("luid", wintypes.LUID if hasattr(wintypes, "LUID") else ctypes.c_uint32 * 2)]
    _fields_ += [("sources", wintypes.ULONG), ("precise", wintypes.BOOL)]


class EnumAdapters(ctypes.Structure):
    _fields_ = [("count", wintypes.ULONG), ("adapters", ctypes.POINTER(AdapterInfo))]


class Query(ctypes.Structure):
    _fields_ = [("handle", wintypes.UINT), ("type", ctypes.c_int), ("data", ctypes.c_void_p), ("size", wintypes.UINT)]


class AdapterPerf(ctypes.Structure):
    _fields_ = [("index", ctypes.c_uint32)]
    _fields_ += [(n, ctypes.c_uint64) for n in ("memory", "memory_max", "memory_max_oc", "bandwidth", "pcie")]
    _fields_ += [(n, wintypes.ULONG) for n in ("fan", "power", "temperature")] + [("override", ctypes.c_ubyte)]


class NodePerf(ctypes.Structure):
    _fields_ = [("node", ctypes.c_uint32), ("index", ctypes.c_uint32)]
    _fields_ += [(n, ctypes.c_uint64) for n in ("frequency", "frequency_max", "frequency_max_oc")]
    _fields_ += [(n, wintypes.ULONG) for n in ("voltage", "voltage_max", "voltage_max_oc")] + [("latency", ctypes.c_uint64)]


REGISTRY_INFO, NODE_PERF, ADAPTER_PERF = 8, 61, 62
gdi = ctypes.WinDLL("gdi32")


def mhz(value: int) -> str:
    """Windows asks for hertz, but AMD's drivers answer in MHz (RX 5500M) or in units of 10 kHz (integrated)."""
    return f"{value if value < 10_000 else value / 100 if value < 10_000_000 else value / 1e6:.0f} MHz"


def query(handle: int, kind: int, data) -> int:
    request = Query(handle, kind, ctypes.addressof(data), ctypes.sizeof(data))
    return gdi.D3DKMTQueryAdapterInfo(ctypes.byref(request)) & 0xFFFFFFFF


def adapters() -> list[tuple[str, int]]:
    listing = EnumAdapters(0, None)
    gdi.D3DKMTEnumAdapters2(ctypes.byref(listing))
    found = (AdapterInfo * listing.count)()
    listing.adapters = found
    gdi.D3DKMTEnumAdapters2(ctypes.byref(listing))
    result = []
    for item in found[: listing.count]:
        names = (ctypes.c_wchar * 260 * 4)()
        query(item.handle, REGISTRY_INFO, names)
        result.append((names[0].value or "?", item.handle))
    return result


def main() -> None:
    seconds, interval = (float(v) for v in (sys.argv[1:] + ["10", "1"][len(sys.argv) - 1 :])[:2])
    gpus = adapters()
    start = time.time()
    while time.time() - start < seconds:
        parts = []
        for name, handle in gpus:
            memory, node = AdapterPerf(), NodePerf()
            errors = query(handle, ADAPTER_PERF, memory), query(handle, NODE_PERF, node)
            if any(errors):
                continue
            parts.append(f"{name}: memory {mhz(memory.memory)}, core {mhz(node.frequency)}, {memory.temperature / 10:.0f} C")
        print(f"{time.strftime('%H:%M:%S')}  " + " | ".join(parts), flush=True)
        time.sleep(interval)


if __name__ == "__main__":
    main()
