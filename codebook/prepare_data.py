"""
PM-GOV Framework — fetch the four public datasets the demonstrations use.

    python prepare_data.py --out ./data

Downloads from the publishers' own sites, checks what can be checked, and arranges the
files the way demo1..demo5 expect them. Nothing is redistributed with this repository.

    C-MAPSS FD001      data.nasa.gov (NASA Prognostics Center of Excellence)
    CWRU bearing data  engineering.case.edu/bearingdatacenter
    UCI hydraulic      archive.ics.uci.edu/dataset/447   CC BY 4.0
    AI4I 2020          archive.ics.uci.edu/dataset/601   CC BY 4.0

TWO TRAPS IN THE CWRU ARCHIVE, handled here and in demo2's loader
    1. The four healthy baseline recordings (97-100) are sampled at 48 kHz; the
       drive-end fault recordings used here are 12 kHz. The evidence is in the signal:
       read at 48 kHz, files 98, 99 and 100 all carry a line at 360.0 Hz and another
       at 720.0 Hz (60 Hz mains harmonics) whatever the shaft speed. Read at 12 kHz
       that same line falls at 90.0 Hz, which is no mains harmonic. A classifier fed
       the mixture separates healthy from faulty on SAMPLING RATE and scores
       near-perfectly for the wrong reason. The files are named *_48k.mat so the
       loader decimates them.
    2. 99.mat contains recording 98 as well as recording 99. Taking the first array
       puts the same recording in the dataset twice, and possibly on both sides of a
       by-recording split. The loader takes the highest-numbered array.
"""

import argparse
import hashlib
import io
import os
import urllib.request
import zipfile

NASA = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
UCI_HYD = ("https://archive.ics.uci.edu/static/public/447/"
           "condition+monitoring+of+hydraulic+systems.zip")
UCI_AI4I = ("https://archive.ics.uci.edu/static/public/601/"
            "ai4i+2020+predictive+maintenance+dataset.zip")
CWRU = "https://engineering.case.edu/sites/default/files/{}.mat"

SHA256 = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}

# CWRU file number -> name. First file of each group is load 0 hp; the next three are
# 1, 2 and 3 hp. Fault diameters 0.007, 0.014 and 0.021 inch; outer race at 6 o'clock.
CWRU_GROUPS = {
    97: "Normal_{}_48k", 105: "IR007_{}", 169: "IR014_{}", 209: "IR021_{}",
    118: "B007_{}", 185: "B014_{}", 222: "B021_{}",
    130: "OR007@6_{}", 197: "OR014@6_{}", 234: "OR021@6_{}",
}


def fetch(url):
    print("   ", url)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./data")
    ap.add_argument("--only", nargs="*", default=["cmapss", "cwru", "hydraulic", "ai4i"])
    args = ap.parse_args()

    if "cmapss" in args.only:
        d = os.path.join(args.out, "cmapss"); os.makedirs(d, exist_ok=True)
        z = zipfile.ZipFile(io.BytesIO(fetch(NASA)))
        for name, want in SHA256.items():
            member = next(n for n in z.namelist() if os.path.basename(n) == name)
            blob = z.read(member)
            got = hashlib.sha256(blob).hexdigest()
            if got != want:
                raise SystemExit(f"{name}: checksum {got} != expected {want}")
            open(os.path.join(d, name), "wb").write(blob)
    if "cwru" in args.only:
        d = os.path.join(args.out, "cwru"); os.makedirs(d, exist_ok=True)
        for first, pattern in CWRU_GROUPS.items():
            for load in range(4):
                open(os.path.join(d, pattern.format(load) + ".mat"), "wb").write(
                    fetch(CWRU.format(first + load)))
    if "hydraulic" in args.only:
        d = os.path.join(args.out, "hydraulic"); os.makedirs(d, exist_ok=True)
        z = zipfile.ZipFile(io.BytesIO(fetch(UCI_HYD)))
        for n in z.namelist():
            if n.endswith(".txt"):
                open(os.path.join(d, os.path.basename(n)), "wb").write(z.read(n))
    if "ai4i" in args.only:
        os.makedirs(args.out, exist_ok=True)
        z = zipfile.ZipFile(io.BytesIO(fetch(UCI_AI4I)))
        open(os.path.join(args.out, "ai4i2020.csv"), "wb").write(z.read("ai4i2020.csv"))
    print("done ->", args.out)


if __name__ == "__main__":
    main()
