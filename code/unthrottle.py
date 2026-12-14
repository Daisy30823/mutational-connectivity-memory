import ctypes, sys
def unthrottle():
    if sys.platform != "win32":
        return False
    try:
        class S(ctypes.Structure):
            _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]
        k = ctypes.windll.kernel32
        st = S(1, 1, 0)
        ok = k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st))
        k.SetPriorityClass(k.GetCurrentProcess(), 0x20)
        return bool(ok)
    except Exception:
        return False
unthrottle()
