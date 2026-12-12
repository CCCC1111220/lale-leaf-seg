import numpy as np

_aliases = {
    "long": int,
    "ulong": np.uint if hasattr(np, "uint") else int,
    "longlong": np.int64,
    "ulonglong": np.uint64,
    "uintc": np.uint32,
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
    "str": str,
    "unicode": str,
}
for _k, _v in _aliases.items():
    try:
        if not hasattr(np, _k):
            setattr(np, _k, _v)
    except Exception:
        pass
