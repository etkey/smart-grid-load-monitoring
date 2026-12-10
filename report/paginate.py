"""Read a rendered PDF and record the page label of every heading, table and figure caption (for CONTENTS and the lists)."""
import json, subprocess, sys, re
pdf, heads = sys.argv[1], json.load(open(sys.argv[2]))
n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
pages = [subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), "-layout", pdf, "-"], capture_output=True, text=True).stdout for i in range(1, n + 1)]
lines = [[l.strip() for l in p.splitlines() if l.strip()] for p in pages]
label = [ls[-1] if ls else "" for ls in lines]
body0 = next(i for i, ls in enumerate(lines) if ls and ls[0].startswith("1. INTRODUCTION"))
out = {}
def find(t, lo, hi, exact=False):
    key = t[:40]
    for i in range(lo, hi):
        if any((l == t) if exact else l.startswith(key) for l in lines[i]): return label[i]
    return None
for t in heads["front"]:
    out[t] = find(t, 1, body0, exact=True)
for t in heads["heads"] + heads["tables"] + heads["figures"]:
    out[t] = find(t, body0, n)
miss = [k for k, v in out.items() if v is None]
print("labels:", label); print("missing:", miss)
json.dump(out, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
if miss:
    sys.exit(f"paginate.py: missing page labels for: {miss}")
