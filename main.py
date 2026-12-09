#!/usr/bin/env python3
"""Astral Age Sprint entrypoint (stdlib only).

The video was made before entry by build_video.py, run on the
builder's own machine; its contact sheet keyframes.jpg sits beside
this file. This program hands the sheet in: it copies keyframes.jpg
to $MAKEFUN_OUTPUT_DIR/entry.png and prints that path.
"""

import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    sheet = os.path.join(here, "keyframes.jpg")
    if not os.path.isfile(sheet):
        raise SystemExit("keyframes.jpg is missing from the repository")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(sheet, out)
    print(out)


if __name__ == "__main__":
    main()
