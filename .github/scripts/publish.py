"""Stage only reviewed GitHub Release assets. Never build, install or upload here."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

REPO = "vanyoudoor/batchforecast"
OWNER_ID = 90190491
VERSION = "0.6.0"
PREVIOUS = "0.5.1"
TAG = "v" + VERSION
COMMIT = "d31fc5ccbc93db0aa5723004b62d3526b261c84d"
RELEASE_ID = 501664982
ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / ".github/releases" / (VERSION + ".sha256")
DIGEST = "3d824dd73db16c9d87530eaf87a7cba9c9fccd807453ef91e879efd43d066ba1"
BATCHES = {
    "foundations": ("series-plan", "baselines"),
    "metrics": ("calibration", "eval"),
    "native": ("models",),
    "main": ("main",),
}
ALL = sum(BATCHES.values(), ())
BATCHES["all"] = ALL


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def name(key):
    require(key in ALL, "Unknown package")
    return "batchforecast" if key == "main" else "batchforecast-" + key


def files():
    data = MANIFEST.read_bytes()
    require(hashlib.sha256(data).hexdigest() == DIGEST, "Unapproved manifest")
    hashes = {n: h for h, n in map(str.split, data.decode().splitlines())}
    require(len(hashes) == 14, "Unexpected release file count")
    result = {}
    for key in ALL:
        prefix = name(key).replace("-", "_") + "-" + VERSION
        tags = (["cp{0}-cp{0}-manylinux_2_34_x86_64".format(v) for v in (312, 313, 314)]
                if key == "models" else ["py3-none-any"])
        expected = [prefix + ".tar.gz", *(prefix + "-" + t + ".whl" for t in tags)]
        result[key] = {n: hashes.pop(n) for n in expected}
    require(not hashes, "Unexpected release files")
    return result


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", "repos/" + REPO + path]))


def check_release():
    ref = api("/git/ref/tags/" + TAG)["object"]
    sha = api("/git/tags/" + ref["sha"])["object"]["sha"] if ref.get("type") == "tag" else ref["sha"]
    require(sha == COMMIT, "Tag moved")
    release = api("/releases/tags/" + TAG)
    require(release["id"] == RELEASE_ID and release["tag_name"] == TAG
            and not release["prerelease"] and not release["draft"], "Unexpected release")


def check_live(keys):
    require(os.environ["GITHUB_REPOSITORY"] == REPO and os.environ["GITHUB_REF"] == "refs/heads/main"
            and os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch", "Not a main-branch dispatch")
    require(os.environ["GITHUB_SHA"] == api("/commits/main")["sha"], "Stale workflow commit")
    require(api("")["visibility"] == "public" and api("/branches/main")["protected"],
            "Public repository with protected main required")
    for key in keys:
        path = "/environments/pypi-" + key
        env = api(path)
        require(any(rule["type"] == "required_reviewers" and
                    any(r["type"] == "User" and r["reviewer"]["id"] == OWNER_ID
                        for r in rule["reviewers"]) for rule in env["protection_rules"]),
                f"Owner approval rule missing for {key}")
        require(not env["can_admins_bypass"], f"Disable approval bypass for {key}")
        rules = api(path + "/deployment-branch-policies")
        require(rules["total_count"] == 1 and
                [(r["type"], r["name"]) for r in rules["branch_policies"]] == [("branch", "main")],
                f"Require main-only deployment for {key}")


def verify_directory(directory, expected):
    require(not directory.is_symlink() and {p.name for p in directory.iterdir()} == set(expected),
            "Unexpected staging contents")
    for filename, digest in expected.items():
        p = directory / filename
        require(not p.is_symlink() and p.is_file()
                and hashlib.sha256(p.read_bytes()).hexdigest() == digest, f"Bad file: {filename}")


def stage(directory, expected):
    directory.mkdir()
    cmd = ["gh", "release", "download", TAG, "--repo", REPO, "--dir", str(directory)]
    for filename in expected:
        cmd.extend(["--pattern", filename])
    subprocess.run(cmd, check=True)
    verify_directory(directory, expected)


def pypi(key):
    url = f"https://pypi.org/pypi/{name(key)}/json"
    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def exists(key, expected):
    project = pypi(key)
    if key == "models":
        if project is None:
            return False  # First publication using the pending trusted publisher.
        require(set(project["releases"]) == {VERSION},
                "Unexpected existing batchforecast-models project; review manually")
    else:
        require(project is not None and PREVIOUS in project["releases"],
                f"{name(key)}: expected existing PyPI project with {PREVIOUS}; review manually")
    if VERSION not in project["releases"]:
        return False
    entries = project["releases"][VERSION]
    require(len(entries) == len(expected) and not any(e["yanked"] for e in entries)
            and {e["filename"]: e["digests"]["sha256"] for e in entries} == expected,
            f"{name(key)}: partial upload, yanked file or digest conflict for {VERSION}; review manually")
    print(f"{name(key)} {VERSION}: existing files match manifest")
    return True


def require_published(keys, manifest):
    for attempt in range(5):
        missing = [key for key in keys if not exists(key, manifest[key])]
        if not missing:
            return
        if attempt < 4:
            time.sleep(15)
    raise RuntimeError(f"Missing from PyPI: {missing}")


def output(key, value):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        print(key + "=" + json.dumps(value, separators=(",", ":")), file=stream)


def plan(batch, live):
    keys = BATCHES[batch]
    manifest = files()
    check_release()
    if live:
        check_live(keys)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "release"
        stage(directory, {n: h for group in manifest.values() for n, h in group.items()})
        subprocess.run(["python3", "-I", str(ROOT / ".github/scripts/check_release.py"), str(directory)],
                       check=True)
        pending = []
        for key in keys:
            package = Path(tmp) / key
            package.mkdir()
            for filename in manifest[key]:
                shutil.copyfile(directory / filename, package / filename)
            verify_directory(package, manifest[key])
            if not exists(key, manifest[key]):
                pending.append(key)
            print(f"Verified {name(key)} -> pypi-{key}: {len(manifest[key])} files")
    if live and batch == "main":
        require_published(ALL[:-1], manifest)
    output("modules", [k for k in pending if k != "main"])
    output("main", "main" in pending)
    print("Live preflight" if live else "Dry run only; no OIDC or uploads", batch, pending)


def prepare(key):
    check_release()
    check_live([key])
    manifest = files()
    if key == "main":
        require_published(ALL[:-1], manifest)
    require(not exists(key, manifest[key]), "Already published; dispatch again for a fresh plan")
    stage(Path("dist"), manifest[key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("plan")
    preflight.add_argument("batch", choices=BATCHES)
    preflight.add_argument("--live", action="store_true")
    commands.add_parser("stage").add_argument("key", choices=ALL)
    commands.add_parser("verify").add_argument("batch", choices=BATCHES)
    args = parser.parse_args()
    if args.command == "plan":
        plan(args.batch, args.live)
    elif args.command == "stage":
        prepare(args.key)
    else:
        require_published(BATCHES[args.batch], files())
