"""Execute the tutorial notebooks in place, printing timestamped progress per cell.

Usage (from any folder)::

    python execute.py               # all notebooks in the tutorial folder
    python execute.py 05 08         # only notebooks whose name contains '05' or '08'
    python execute.py --dir DIR     # notebooks in another folder

Each notebook runs with its own folder as the working directory, as in Jupyter.
Outputs are saved even if a cell fails; the failed notebooks are listed at the end
and the exit code is 1. Requires ``nbformat``, ``nbclient`` and ``ipykernel``.
"""
import argparse
import glob
import os
import sys
import time

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

TUTORIAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T0 = time.perf_counter()


def log(*a):
    print(f'[{time.perf_counter() - T0:7.1f}s]', *a, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('only', nargs='*', help='run only notebooks whose name contains one of these')
    p.add_argument('--dir', default=TUTORIAL, help='notebook folder (default: the tutorial folder)')
    p.add_argument('--timeout', type=int, default=1800, help='per-cell timeout in seconds')
    args = p.parse_args()

    folder = os.path.abspath(args.dir)
    paths = sorted(glob.glob(os.path.join(folder, '*.ipynb')))
    if args.only:
        paths = [q for q in paths if any(o in os.path.basename(q) for o in args.only)]

    failed = []
    for path in paths:
        name = os.path.basename(path)
        nb = nbformat.read(path, as_version=4)
        n_code = sum(c.cell_type == 'code' for c in nb.cells)
        log(f'start {name} ({n_code} code cells)')
        client = NotebookClient(nb, timeout=args.timeout, kernel_name='python3',
                                resources={'metadata': {'path': folder}})
        t_nb = time.perf_counter()
        try:
            with client.setup_kernel():
                done = 0
                for i, cell in enumerate(nb.cells):
                    if cell.cell_type != 'code':
                        continue
                    t_c = time.perf_counter()
                    client.execute_cell(cell, i)
                    done += 1
                    log(f'  {name}: cell {done}/{n_code} done in {time.perf_counter() - t_c:.1f}s')
            log(f'OK {name} in {time.perf_counter() - t_nb:.0f}s')
        except CellExecutionError as e:
            failed.append(name)
            log(f'FAILED {name}: {str(e)[-1500:]}')
        nbformat.write(nb, path)

    log('failed:', failed if failed else 'none')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
