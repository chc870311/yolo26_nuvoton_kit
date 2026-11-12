#!/usr/bin/env python
"""Read the armlink .map of a built project and report the real Flash / SRAM usage.

    python tools/check_map.py <project>/KEIL/Listings/<name>.map [--build-info <project>/BUILD_INFO.json]

gen_project.py can only estimate the code size before the first build; this prints the
measured numbers, checks them against the board (2 MiB Flash, SRAM regions from the
scatter file), and prints the fields measurements/<model>/board.json asks for.
Stdlib only.

(Keil writes the map to the Listings folder when "Linker Listing" is enabled -- it is, in
the Nuvoton template this project is generated from.)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

FLASH_BYTES = 2 * 1024 * 1024

# scatter regions -> (physical budget in bytes, what lives there)
SRAM_BUDGET = {
    "DTCM": (128 * 1024, "RW/ZI (+ heap + stack reserved separately)"),
    "SRAM2": (320 * 1024, "camera frame buffers"),
    "SRAM01": (1024 * 1024, "tensor arena + NMS candidates + mask buffer"),
}

EXEC_RE = re.compile(
    r"Execution Region (\S+) \(Exec base: (0x[0-9a-fA-F]+), Load base: (0x[0-9a-fA-F]+), "
    r"Size: (0x[0-9a-fA-F]+), Max: (0x[0-9a-fA-F]+)([^)]*)\)")
LOAD_RE = re.compile(r"Load Region (\S+) \(Base: (0x[0-9a-fA-F]+), Size: (0x[0-9a-fA-F]+), Max: (0x[0-9a-fA-F]+)")
TOTAL_RE = {
    "ro": re.compile(r"Total RO\s+Size \(Code \+ RO Data\)\s+(\d+)"),
    "rw": re.compile(r"Total RW\s+Size \(RW Data \+ ZI Data\)\s+(\d+)"),
    "rom": re.compile(r"Total ROM Size \(Code \+ RO Data \+ RW Data\)\s+(\d+)"),
}


def kib(n: int) -> str:
    return f"{n / 1024:8.1f} KiB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("map", help="armlink .map file")
    ap.add_argument("--build-info", help="BUILD_INFO.json of the project (adds the model size split)")
    a = ap.parse_args()

    text = Path(a.map).read_text(encoding="utf-8", errors="replace")
    totals = {k: int(m.group(1)) for k, r in TOTAL_RE.items() if (m := r.search(text))}
    if "rom" not in totals:
        sys.exit("no 'Total ROM Size' line found -- is this an armlink map with totals enabled?")

    regions = {}
    for m in EXEC_RE.finditer(text):
        regions[m.group(1)] = {"base": int(m.group(2), 16), "size": int(m.group(4), 16),
                               "max": int(m.group(5), 16), "attrs": m.group(6)}
    loads = {m.group(1): int(m.group(3), 16) for m in LOAD_RE.finditer(text)}

    problems = []
    rom = totals["rom"]
    print("Flash")
    print(f"  image (code + RO + RW init) {kib(rom)}  of {kib(FLASH_BYTES)}  "
          f"-> {kib(FLASH_BYTES - rom)} free")
    if rom > FLASH_BYTES:
        problems.append("Flash image exceeds 2 MiB")
    model_bytes = None
    if a.build_info:
        info = json.loads(Path(a.build_info).read_text(encoding="utf-8"))
        model_bytes = info.get("model_bytes")
        if model_bytes:
            print(f"  of which model               {kib(model_bytes)}")
            print(f"  everything else (code, libs) {kib(rom - model_bytes)}  "
                  f"<- pass this as --code-estimate-kib {int((rom - model_bytes) / 1024) + 1}")
    for name, size in loads.items():
        print(f"  load region {name:<16} {kib(size)}")

    print("SRAM")
    for name, (budget, what) in SRAM_BUDGET.items():
        r = regions.get(name)
        if r is None:
            print(f"  {name:<8} (not in map)")
            continue
        print(f"  {name:<8} {kib(r['size'])} of {kib(budget)}  {what}")
        if r["size"] > budget:
            problems.append(f"{name} uses {r['size']} bytes > {budget}")

    print("\nfor measurements/<model>/board.json:")
    print(json.dumps({"flash_bytes": rom,
                      "flash_bytes_model": model_bytes,
                      "flash_bytes_code": rom - model_bytes if model_bytes else None,
                      "sram_region_bytes": {n: regions[n]["size"] for n in SRAM_BUDGET if n in regions}},
                     indent=2))
    print("(the arena actually used is printed on the UART at boot by TFLM: 'arena_used_bytes')")

    for p in problems:
        print(f"PROBLEM: {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
