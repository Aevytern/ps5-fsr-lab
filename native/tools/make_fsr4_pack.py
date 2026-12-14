#!/usr/bin/env python3
"""ps5-fsr-lab: build fsr4.pack - the ONE file of AMD FSR 4 material the tool needs (not shipped with this project).

usage: python3 make_fsr4_pack.py <folder> [out=fsr4.pack]
<folder> holds the FSR 4 passes exported for the PS5 (bbNN.spv / .bind / .grp, the ones chain.txt names), weights.bin
and initializers.bin. The tool's own passes (esm, rcas) and chain.txt are built into the ELF and are not packed.
Put the result at /data/ps5-fsr4/fsr4.pack on the console.

Format: "FSR4PACK", u32 version 1, u32 count, count x {char name[32]; u32 offset; u32 size}, then the data.
"""
import os
import struct
import sys

CHAIN = "bb00 esm bb01 bb03 bb05 bb07 bb09 bb11 bb13 bb15 bb17 bb19 bb21 bb23 bb25 bb27 rcas".split()
BUILTIN = {"esm", "rcas"}


def main():
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "fsr4.pack"
    names = ["initializers.bin", "weights.bin"]
    for n in CHAIN:
        if n in BUILTIN:
            continue
        names += [n + ".spv", n + ".bind", n + ".grp"]
    blobs = []
    for n in names:
        p = os.path.join(src, n)
        if not os.path.isfile(p):
            sys.exit("missing: " + p)
        blobs.append(open(p, "rb").read())
    if len(blobs[0]) != 131072:
        sys.exit("initializers.bin must be 131072 bytes")
    head = 16 + 40 * len(names)
    table, off = b"", head
    for n, b in zip(names, blobs):
        table += struct.pack("<32sII", n.encode(), off, len(b))
        off += len(b)
    with open(out, "wb") as f:
        f.write(b"FSR4PACK" + struct.pack("<II", 1, len(names)) + table + b"".join(blobs))
    print("%s: %d files, %d bytes" % (out, len(names), off))


if __name__ == "__main__":
    main()
