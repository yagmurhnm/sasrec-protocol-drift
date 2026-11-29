#!/usr/bin/env python3
"""Check the sha256 digests recorded in the seal files against the files in this repository.

Usage:  python tools/verify_seals.py

Every 64-hex digest found in deney_workspace/.../sonuclar/muhurlu/*MUHUR*.json is looked up among the
sha256 digests of all files in the repository. A digest that is not found belongs to a file that is not
distributed here (raw Colab zip archives, interrupted runs, heartbeat files, or files whose item-ID and
timestamp columns were removed for MovieLens licensing reasons; see REDACTIONS.md).
"""
import glob
import hashlib
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEALS = glob.glob(os.path.join(ROOT, "deney_workspace", "*", "sonuclar", "muhurlu", "*MUHUR*.json"))

digests = {}
for d, _, files in os.walk(ROOT):
    if os.sep + ".git" in d:
        continue
    for f in files:
        p = os.path.join(d, f)
        with open(p, "rb") as h:
            digests[hashlib.sha256(h.read()).hexdigest()] = os.path.relpath(p, ROOT)

for seal in sorted(SEALS):
    found = set(re.findall(r"\b[0-9a-f]{64}\b", open(seal, encoding="utf-8").read()))
    hit = sorted(digests[h] for h in found if h in digests)
    print(f"{os.path.basename(seal)}: {len(hit)}/{len(found)} sealed digests match a file in this repository")
