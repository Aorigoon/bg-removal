"""Resolve dataset locations across environments (Kaggle / Colab / VM).

Kaggle mounts attached datasets differently depending on how the kernel
was created:

- Notebook kernels: /kaggle/input/<slug>/
- Script kernels pushed via the API: /kaggle/input/datasets/<owner>/<slug>/

This helper checks both layouts (directory listings only — no recursive
walk of the dataset contents, which would be slow on 100k+ files).
"""

from pathlib import Path


def find_input_dir(*names: str, base: str | Path = "/kaggle/input") -> Path:
    """Find a dataset directory by name under a Kaggle-style input root."""
    root = Path(base)
    for name in names:
        p = root / name
        if p.is_dir():
            return p
    datasets = root / "datasets"
    if datasets.is_dir():
        for owner in datasets.iterdir():
            if not owner.is_dir():
                continue
            for name in names:
                p = owner / name
                if p.is_dir():
                    return p
    return root / names[0]


def resolve_dataset_arg(path: str | None, *names: str) -> str | None:
    """Resolve a --davis-root / --logo-bank style argument.

    If the given path exists, use it as-is. Otherwise try the Kaggle
    input layouts by dataset name. Returns None if nothing matches.
    """
    if path is None:
        return None
    if Path(path).exists():
        return path
    found = find_input_dir(*names)
    if found.exists():
        return str(found)
    return None
