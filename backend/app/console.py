"""Keep the server alive when somebody clicks its console window (Windows).

A click in a classic Windows console starts a text selection (QuickEdit), and
every write to that console then blocks until the selection ends. The server logs
from its event loop, so the next request froze the whole API while the port
stayed open, and the dashboard fell back to demo data (2026-12-12).
"""
from __future__ import annotations

import sys

_STD_INPUT, _QUICK_EDIT, _EXTENDED = -10, 0x0040, 0x0080


def disable_quick_edit() -> bool:
    """Turn QuickEdit off for this console; False when there is no Windows console."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetStdHandle.restype = wintypes.HANDLE
    k32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    handle, mode = k32.GetStdHandle(_STD_INPUT), wintypes.DWORD()
    if not k32.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    return bool(k32.SetConsoleMode(handle, (mode.value & ~_QUICK_EDIT) | _EXTENDED))
