"""Offline check for the complete 0.6.0 release directory. Never uploads."""

import base64
import csv
from email.parser import BytesParser
import hashlib
import io
from pathlib import Path
import sys
import tarfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[2]
VERSION = "0.6.0"
NATIVE = {"batchforecast-models"}
TAGS = [f"cp{v}-cp{v}-manylinux_2_34_x86_64" for v in (312, 313, 314)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inspect_wheel(path, stem, module, project):
    info = stem + ".dist-info/"
    with zipfile.ZipFile(path) as wheel:
        files = {n: wheel.read(n) for n in wheel.namelist() if not n.endswith("/")}
        require(len(wheel.namelist()) == len(set(wheel.namelist())), path)
    record = info + "RECORD"
    remaining = set(files)
    for name, digest, size in csv.reader(io.StringIO(files[record].decode())):
        remaining.remove(name)
        if name != record:
            data = files[name]
            expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            require(digest == "sha256=" + expected and int(size) == len(data), name)
    require(not remaining, remaining)
    for name, data in files.items():
        require(".." not in Path(name).parts and name.startswith((module + "/", info)), name)
        if name.startswith(module + "/") and not name.endswith(".so"):
            require(data == (project / "src" / name).read_bytes(), name)
    for file in (project / "src" / module).rglob("*.py"):
        require(file.relative_to(project / "src").as_posix() in files, file)
    binaries = [n for n in files if n.endswith(".so")]
    if module.replace("_", "-") in NATIVE:
        require(len(binaries) == 3, path)
        for model in ("ets", "arima", "theta"):
            require(sum(n.startswith(f"{module}/{model}/_kernel/_lib.") for n in binaries) == 1, model)
    else:
        require(not binaries, path)
    return files, info + "METADATA", info + "licenses/"


def inspect_sdist(path, stem):
    files = {}
    with tarfile.open(path) as archive:
        for entry in archive:
            if entry.isdir():
                continue
            name = entry.name.removeprefix(stem + "/")
            require(entry.isfile() and name != entry.name and name not in files
                    and not name.startswith("/") and ".." not in Path(name).parts, name)
            files[name] = archive.extractfile(entry).read()
    return files, "PKG-INFO", ""


def check(directory):
    expected = {}
    for project in (ROOT, *sorted((ROOT / "packages").glob("*/"))):
        config = tomllib.loads((project / "pyproject.toml").read_text())["project"]
        name = config["name"]
        require(config["version"] == VERSION, name)
        module = name.replace("-", "_")
        stem = f"{module}-{VERSION}"
        tags = TAGS if name in NATIVE else ["py3-none-any"]
        for suffix in [".tar.gz", *(f"-{tag}.whl" for tag in tags)]:
            path = directory / (stem + suffix)
            require(path.is_file() and not path.is_symlink(), path)
            if suffix == ".tar.gz":
                files, metadata, licenses = inspect_sdist(path, stem)
            else:
                files, metadata, licenses = inspect_wheel(path, stem, module, project)
            msg = BytesParser().parsebytes(files[metadata])
            require(msg["Name"] == name and msg["Version"] == VERSION, path)
            require(msg["License-Expression"] == config["license"], path)
            require(set(msg.get_all("License-File")) == set(config["license-files"]), path)
            require(set(msg.get_all("Project-URL")) ==
                    {f"{k}, {v}" for k, v in config["urls"].items()}, path)
            for file in config["license-files"]:
                require(files[licenses + file] == (project / file).read_bytes(), file)
            expected[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    require(len(expected) == 14 and set(expected) == {f.name for f in directory.iterdir()}, directory)
    for filename, digest in sorted(expected.items()):
        print(f"{digest}  {filename}")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
