import base64, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "docs", "data")
sys.path.insert(0, os.path.join(ROOT, "codebook"))


def f32(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


def u16(a):
    a = np.asarray(a)
    assert a.min() >= 0 and a.max() <= 65535, (a.min(), a.max())
    return base64.b64encode(np.ascontiguousarray(a, dtype="<u2").tobytes()).decode()


def write(name, obj):
    path = os.path.join(OUT, name)
    with open(path, "w") as fh:
        json.dump(obj, fh, separators=(",", ":"), allow_nan=False)
    print(f"{name}: {os.path.getsize(path)/1e6:.2f} MB")
