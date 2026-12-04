"""Tiny LAS writer for tests: builds LAS 1.2/2.0 text (wrapped or not) from arrays."""
import numpy as np


def build_las(depth, curves, *, version="2.0", wrap=False, null=-999.25, depth_unit="m", depth_name="DEPT",
              depth_descr="DEPTH", strt=None, stop=None, step=None, well="TEST WELL", null_in_header=True):
    """curves: list of (mnemonic, unit, description, array). NaN is written as `null`."""
    depth = np.asarray(depth, dtype=float)
    strt = depth[0] if strt is None else strt
    stop = depth[-1] if stop is None else stop
    step = (depth[1] - depth[0]) if step is None and len(depth) > 1 else (step or 0.0)
    strt, stop, step = float(strt), float(stop), float(step)   # numpy 2 repr() would write 'np.float64(...)'
    h = [f"~Version information", f"VERS. {version} : CWLS LOG ASCII STANDARD - VERSION {version}",
         f"WRAP. {'YES' if wrap else 'NO'} : wrap mode", "~Well information",
         f"STRT.{depth_unit} {strt!r} : START DEPTH", f"STOP.{depth_unit} {stop!r} : STOP DEPTH",
         f"STEP.{depth_unit} {step!r} : STEP"]
    if null_in_header:
        h.append(f"NULL. {null!r} : NULL VALUE")
    h += [f"WELL. {well} : WELL", "~Curve information", f"{depth_name} .{depth_unit} : {depth_descr}"]
    h += [f"{m} .{u} : {d}" for m, u, d, _ in curves]
    h.append("~A" if wrap is False else "~A")
    rows = []
    for i in range(len(depth)):
        vals = [(null if not np.isfinite(a[i]) else float(a[i])) for _, _, _, a in curves]
        if wrap:
            rows.append(repr(float(depth[i])))
            for k in range(0, len(vals), 5):
                rows.append(" ".join(repr(v) for v in vals[k:k + 5]))
        else:
            rows.append(" ".join([repr(float(depth[i]))] + [repr(v) for v in vals]))
    return "\n".join(h + rows) + "\n"
