"""Write the tutorial notebooks from the nbXX.py definition files.

The notebooks are written without outputs; run ``execute.py`` afterwards.

Usage (from any folder)::

    python build.py                 # all notebooks, into the tutorial folder
    python build.py 04 06           # only notebooks whose name contains '04' or '06'
    python build.py --out DIR 04    # into another folder

Requires ``nbformat``.
"""
import argparse
import glob
import importlib
import os
import sys

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
TUTORIAL = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('only', nargs='*', help='build only notebooks whose name contains one of these')
    p.add_argument('--out', default=TUTORIAL, help='output folder (default: the tutorial folder)')
    args = p.parse_args()

    defs = sorted(os.path.basename(f)[:-3] for f in glob.glob(os.path.join(HERE, 'nb[0-9][0-9].py')))
    for modname in defs:
        mod = importlib.import_module(modname)
        if args.only and not any(o in mod.NAME for o in args.only):
            continue
        nb = nbf.v4.new_notebook()
        nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3',
                                     'language': 'python'}
        nb.metadata['language_info'] = {'name': 'python'}
        nb.cells = [nbf.v4.new_markdown_cell(src) if kind == 'md' else nbf.v4.new_code_cell(src)
                    for kind, src in mod.CELLS]
        path = os.path.join(args.out, mod.NAME + '.ipynb')
        nbf.write(nb, path)
        print('wrote', path)


if __name__ == '__main__':
    main()
