# Notebook sources

The tutorial notebooks are generated from the Python files in this folder. To change a
notebook, edit its definition here and rebuild, rather than editing the `.ipynb` directly;
otherwise the next rebuild overwrites the change.

| File | Contents |
|---|---|
| `nb00.py` … `nb09.py` | One notebook each: `NAME` (file name) and `CELLS`, a list of `('md', text)` / `('code', source)` |
| `common.py` | Text shared by several notebooks: the set-up cell (`SETUP`) and the note on the MCR settings |
| `build.py` | Writes the notebooks (without outputs) into the tutorial folder |
| `execute.py` | Runs the notebooks in place, with timestamped progress per cell |

Typical use, from any folder:

```
python build.py 04          # rebuild notebook 04 (names containing '04'); no argument = all
python execute.py 04        # run it and save the outputs
```

`build.py` needs `nbformat`; `execute.py` also needs `nbclient` and `ipykernel`.
Rebuilding removes a notebook's outputs, so always run `execute.py` on the rebuilt notebooks.
Notebooks 05, 07 and 08 take one to a few minutes each.
