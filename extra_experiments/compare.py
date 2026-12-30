"""Compare re-run results with the saved results (all files, all columns)."""
import os, sys, numpy as np, pandas as pd
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = ROOT + "/results_used_in_paper"; B = ROOT + "/" + (sys.argv[1] if len(sys.argv) > 1 else "results_rerun")
rows = []
for f in sorted(os.listdir(A)):
    pa, pb = os.path.join(A, f), os.path.join(B, f)
    if not os.path.exists(pb): rows.append((f, "not made by re-run", "")); continue
    if f.endswith(".csv"):
        a, b = pd.read_csv(pa), pd.read_csv(pb)
        if a.shape != b.shape or list(a.columns) != list(b.columns): rows.append((f, "SHAPE DIFFERS", "")); continue
        mx, bad = 0.0, []
        for c in a.columns:
            if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                d = np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float))) if len(a) else 0
                mx = max(mx, 0 if np.isnan(d) else d)
            elif not (a[c].astype(str) == b[c].astype(str)).all(): bad.append(c)
        note = "(fit_s is run time)" if f == "cv_best_params.csv" else ""
        rows.append((f, "OK" if mx < 1e-9 and not bad else "DIFF", f"max abs diff {mx:.2e} {bad} {note}"))
    elif f.endswith(".npz"):
        a, b = np.load(pa), np.load(pb); mx = max(np.abs(a[k] - b[k]).max() for k in a.files)
        rows.append((f, "OK" if mx < 1e-9 else "DIFF", f"max abs diff {mx:.2e}"))
    elif f.endswith(".png"):
        a = np.asarray(Image.open(pa).convert("RGB")).astype(int); b = np.asarray(Image.open(pb).convert("RGB")).astype(int)
        rows.append((f, "same plot" if a.shape == b.shape else "SIZE DIFFERS", f"changed pixels {np.mean(np.abs(a-b).sum(axis=2)>0):.2%}" if a.shape == b.shape else ""))
    else: rows.append((f, "text log, not compared", ""))
df = pd.DataFrame(rows, columns=["file", "status", "detail"]); pd.set_option("display.width", 200, "display.max_colwidth", 90)
print(df.to_string(index=False)); df.to_csv(ROOT + "/comparison.csv", index=False)
