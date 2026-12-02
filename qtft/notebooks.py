"""Notebooks of a run: analysis, animation and EM comparison, made from the templates in qtft/notebook_templates/
(the one place where their design lives) and written to <run>/notebooks/; a sweep gets its sweep analysis in
<sweep>/notebooks/.

The templates are ordinary notebooks with two placeholders: {{run_dir}} (a Python expression for the run folder:
data_path() / "<group>" / "<name>" inside the data folder, else the absolute path) and {{run_name}} (the folder
name). Nothing else differs between runs. No matplotlib; plain JSON.
"""

from __future__ import annotations

import json
import shutil
from contextlib import contextmanager
from pathlib import Path

from .params import data_path

TEMPLATE_DIR = Path(__file__).resolve().parent / "notebook_templates"
NOTEBOOK_DIR = "notebooks"
RUN_NOTEBOOKS = ("analysis", "animation", "em_comparison")
SWEEP_NOTEBOOKS = ("sweep_analysis",)


def _run_expression(folder: Path) -> str:
    """Python expression for the folder: relative to data_path() if inside it (survives moving the repository),
    else the absolute path."""
    folder = Path(folder).expanduser().resolve()
    try:
        parts = folder.relative_to(data_path().resolve()).parts
    except ValueError:
        return f"Path({str(folder)!r})"
    return " / ".join(["data_path()", *(json.dumps(p, ensure_ascii=False) for p in parts)])


def _fill(template: str, folder: Path) -> dict:
    nb = json.loads((TEMPLATE_DIR / f"{template}.ipynb").read_text())
    values = {"{{run_dir}}": _run_expression(folder), "{{run_name}}": Path(folder).name}
    for cell in nb["cells"]:
        text = "".join(cell["source"])
        for key, value in values.items():
            text = text.replace(key, value)
        cell["source"] = text.splitlines(True)
    return nb


def _write(folder: Path, templates, overwrite: bool) -> list[Path]:
    out_dir = Path(folder) / NOTEBOOK_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in templates:
        path = out_dir / f"{name}.ipynb"
        text = json.dumps(_fill(name, folder), indent=1, ensure_ascii=False) + "\n"
        if path.exists():
            if not overwrite or path.read_text() == text:
                continue
            path.replace(out_dir / f"{name}.old.ipynb")       # keep the edited copy (replaces an older .old)
        tmp = path.with_suffix(".ipynb.tmp")
        tmp.write_text(text)
        tmp.replace(path)
        written.append(path)
    return written


def make_notebooks(run_dir, overwrite: bool = False) -> list[Path]:
    """Write analysis.ipynb, animation.ipynb and em_comparison.ipynb for the run to <run>/notebooks/. An existing
    notebook is kept; overwrite=True writes the current template instead and keeps the old one as
    <name>.old.ipynb. Returns the notebooks written. build_run() calls it for every new run."""
    run_dir = Path(run_dir).expanduser()
    if not (run_dir / "params.json").exists():
        raise FileNotFoundError(f"{run_dir} is not a run folder (no params.json)")
    return _write(run_dir, RUN_NOTEBOOKS, overwrite)


def make_sweep_notebook(sweep_dir, overwrite: bool = False) -> list[Path]:
    """Write sweep_analysis.ipynb for the sweep to <sweep>/notebooks/ (as make_notebooks). build_sweep() calls it;
    every variant gets its own run notebooks through build_run()."""
    sweep_dir = Path(sweep_dir).expanduser()
    if not (sweep_dir / "sweep.json").exists():
        raise FileNotFoundError(f"{sweep_dir} is not a sweep folder (no sweep.json)")
    return _write(sweep_dir, SWEEP_NOTEBOOKS, overwrite)


@contextmanager
def kept_notebooks(folder):
    """Keep the notebooks of a run or sweep folder (its notebooks/ and those of its variants) across a rebuild that
    deletes the folder: moved aside before, put back after, replacing the freshly made ones. Notebooks whose folder
    is not rebuilt stay in the hidden folder .<name>.notebooks next to it (printed)."""
    folder = Path(folder)
    found = [d for d in [folder / NOTEBOOK_DIR, *folder.glob(f"*/{NOTEBOOK_DIR}")] if d.is_dir()]
    aside = folder.parent / f".{folder.name}.notebooks"
    for d in found:
        dest = aside / d.relative_to(folder)
        dest.parent.mkdir(parents=True, exist_ok=True)
        d.rename(dest)
    try:
        yield
    finally:
        for d in found:
            if d.parent.is_dir():
                if d.exists():
                    shutil.rmtree(d)
                (aside / d.relative_to(folder)).rename(d)
        if aside.exists():
            left = [n for n in aside.rglob("*.ipynb")]
            if left:
                print(f"notebooks of folders that were not rebuilt kept in {aside}")
            else:
                shutil.rmtree(aside)
