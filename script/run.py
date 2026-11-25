"""Run an analysis with the source paths recorded in its frozen checkpoints."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".workflows"


def install(source: Path, target: Path, *, link: bool = False):
    """Publish one link atomically. Source hard links preserve __file__.resolve()."""
    if link:
        relative = os.path.relpath(source, target.parent)
        if target.is_symlink() and target.readlink() == Path(relative):
            return
        if target.exists() and not target.is_symlink():
            raise FileExistsError(f"Existing workflow artifact conflicts with link to {source}: {target}")
    elif target.is_file() and not target.is_symlink() and target.samefile(source):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        new = Path(temp) / "new"
        if link:
            new.symlink_to(relative)
        else:
            os.link(source, new)
        new.replace(target)


def prepare() -> dict[Path, Path]:
    """Build the local execution view from canonical sources and shared stores."""
    layout = tomllib.loads((ROOT / "config/workflows.toml").read_text())
    sources = {}
    links = {RUNTIME / old: ROOT / new for old, new in layout["links"].items()}

    def mount(source, destination):
        for path in source.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                sources[path] = destination / path.relative_to(source)

    for name, old in layout["experiments"].items():
        source = ROOT / "script" / name
        target = RUNTIME / old
        for file in source.iterdir():
            if file.is_file():
                folder = target / "scripts" if file.suffix in {".py", ".sh"} else target
                sources[file] = folder / file.name
        mount(source / "model", target / "model")
        mount(ROOT / "config" / name, target / "config")
        links[target / "results"] = ROOT / "results" / name
        suite = ROOT / "tests" / Path(name).name
        if suite.is_dir():
            links[target / "checks"] = suite

    for dataset in (ROOT / "script/processing").iterdir():
        if not dataset.is_dir() or dataset.name.startswith((".", "_")):
            continue
        target = RUNTIME / "data" / dataset.name
        mount(dataset, target / "processing")
        settings = ROOT / "config/processing" / dataset.name
        for stage in settings.glob("*"):
            mount(stage, target / "processing" / stage.name / "config")
        store = ROOT / "data" / dataset.name
        for member in (("raw",) if dataset.name == "evo2" else ("raw", "processed")):
            (store / member).mkdir(parents=True, exist_ok=True)
            links[target / member] = store / member
        if (store / "README.md").is_file():
            links[target / "README.md"] = store / "README.md"

    evolution = ROOT / "script/evolution"
    historical = RUNTIME / "src/te_evolution"
    for file in evolution.iterdir():
        if file.is_file():
            sources[file] = historical / file.name
    for name in ("ltr10c", "ltr_discovery", "sequence_pca"):
        target = historical / ("ltr10c_evolution" if name == "ltr10c" else name)
        for file in (evolution / name).iterdir():
            if file.is_file():
                folder = target / "scripts" if file.suffix == ".py" else target
                sources[file] = folder / file.name

    for name in ("software", "shared", "reference", "genome_references", "ltr10c_evolution"):
        links[RUNTIME / "data" / name] = ROOT / "data" / name
    links[RUNTIME / ".venv"] = ROOT / ".venv"
    links[RUNTIME / "AGENTS.md"] = ROOT / "AGENTS.md"

    RUNTIME.mkdir(exist_ok=True)
    with (RUNTIME / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Remove obsolete generated entries when a source is renamed or deleted.
        # Leave any directories and files created by scientific runs alone.
        index = RUNTIME / ".entries.json"
        targets = {*sources.values(), *links}
        previous = json.loads(index.read_text()) if index.exists() else {}
        if isinstance(previous, dict):
            for name, identity in previous.items():
                stale = RUNTIME / name
                if stale in targets or not stale.parent.resolve().is_relative_to(RUNTIME):
                    continue
                if stale.exists() or stale.is_symlink():
                    stat = stale.lstat()
                    if [stat.st_dev, stat.st_ino] == identity:
                        stale.unlink()
        for file, target in sources.items():
            install(file, target)
        for target, source in links.items():
            if source.is_relative_to(ROOT / "results"):
                folder = source.parent if source.suffix else source
                folder.mkdir(parents=True, exist_ok=True)
            install(source, target, link=True)
        entries = {}
        for path in targets:
            stat = path.lstat()
            entries[str(path.relative_to(RUNTIME))] = [stat.st_dev, stat.st_ino]
        if entries != previous:
            with tempfile.NamedTemporaryFile(mode="w", dir=RUNTIME, delete=False) as temp:
                json.dump(entries, temp)
            Path(temp.name).replace(index)
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="prepare paths without running an analysis")
    parser.add_argument("entry", nargs="?", help="Python entry point relative to script/ or the checkout")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if bool(args.entry) == args.prepare:
        parser.error("supply either an entry point or --prepare")
    sources = prepare()
    if args.prepare:
        print(RUNTIME)
        return
    given = Path(args.entry)
    source = (given if given.is_absolute() or given.parts[:1] == ("script",) else ROOT / "script" / given).resolve()
    if source not in sources or source.suffix != ".py":
        parser.error(f"unknown Python workflow entry: {args.entry}")
    def translate(argument):
        option, separator, value = argument.partition("=") if argument.startswith("--") else ("", "", argument)
        if option and not separator:
            return argument
        path = Path(value)
        if path.resolve() in sources:
            value = str(sources[path.resolve()])
        elif path.parts[:1] in {("data",), ("results",), ("config",)} and not (RUNTIME / path).exists():
            value = str(ROOT / path)
        return option + separator + value

    arguments = [translate(arg) for arg in args.arguments]
    os.chdir(RUNTIME)
    os.execv(sys.executable, [sys.executable, str(sources[source]), *arguments])


if __name__ == "__main__":
    main()
