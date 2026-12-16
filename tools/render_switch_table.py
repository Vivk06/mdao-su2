#!/usr/bin/env python3
"""Render the run-configuration switch registry.

Usage::

    python tools/render_switch_table.py [--markdown]
"""

import argparse

from mdao_su2.config.feature_switches import REGISTRY, markdown


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--markdown", action="store_true", help="print the registry as a markdown table")
    args = ap.parse_args(argv)
    if args.markdown:
        print(markdown())
    else:
        for t in REGISTRY:
            print(t.path)


if __name__ == "__main__":
    main()
