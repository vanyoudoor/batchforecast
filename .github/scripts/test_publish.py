"""Offline regression tests for the 0.6.0 release gates."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import publish as p


def project(key, *, include_current=True):
    releases = {p.PREVIOUS: [{"filename": "prev", "digests": {"sha256": "1" * 64}, "yanked": False}]}
    if key == "models":
        releases = {}
    if include_current:
        releases[p.VERSION] = [
            {"filename": filename, "digests": {"sha256": digest}, "yanked": False}
            for filename, digest in p.files()[key].items()
        ]
    return {"releases": releases}


class ReleaseTests(unittest.TestCase):
    def test_batches(self):
        self.assertEqual(p.ALL, ("series-plan", "baselines", "calibration", "eval", "models", "main"))
        self.assertEqual([len(v) for v in p.files().values()], [2, 2, 2, 2, 4, 2])

    def test_conflicts(self):
        expected = p.files()["main"]
        with patch.object(p, "pypi", return_value=project("main", include_current=False)):
            self.assertFalse(p.exists("main", expected))
        with patch.object(p, "pypi", return_value=project("main")):
            self.assertTrue(p.exists("main", expected))
        with patch.object(p, "pypi", return_value=None), self.assertRaises(RuntimeError):
            p.exists("main", expected)
        for change in ["missing", "different", "yanked", "no_previous"]:
            response = project("main")
            entries = response["releases"][p.VERSION]
            if change == "missing":
                entries.pop()
            elif change == "different":
                entries[0]["digests"]["sha256"] = "0" * 64
            elif change == "yanked":
                entries[0]["yanked"] = True
            else:
                response["releases"].pop(p.PREVIOUS)
            with patch.object(p, "pypi", return_value=response), self.assertRaises(RuntimeError):
                p.exists("main", expected)

    def test_models_first_publication(self):
        expected = p.files()["models"]
        with patch.object(p, "pypi", return_value=None):
            self.assertFalse(p.exists("models", expected))
        with patch.object(p, "pypi", return_value=project("models")):
            self.assertTrue(p.exists("models", expected))
        for data in [project("main"), project("models", include_current=False)]:
            with patch.object(p, "pypi", return_value=data), self.assertRaises(RuntimeError):
                p.exists("models", expected)
        data = project("models")
        data["releases"][p.VERSION].pop()
        with patch.object(p, "pypi", return_value=data), self.assertRaises(RuntimeError):
            p.exists("models", expected)

    def test_changed_tag(self):
        with patch.object(p, "api", return_value={"object": {"sha": "moved"}}), self.assertRaises(RuntimeError):
            p.check_release()

    def test_staging_rejects_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            f = d / "file"
            f.write_bytes(b"approved")
            expected = {"file": p.hashlib.sha256(f.read_bytes()).hexdigest()}
            p.verify_directory(d, expected)
            (d / "extra").touch()
            with self.assertRaises(RuntimeError):
                p.verify_directory(d, expected)
            (d / "extra").unlink()
            f.write_bytes(b"changed")
            with self.assertRaises(RuntimeError):
                p.verify_directory(d, expected)

    def test_main_requires_every_module(self):
        with patch.object(p.time, "sleep"), patch.object(p, "pypi", side_effect=project):
            p.require_published(p.ALL[:-1], p.files())
        with patch.object(p.time, "sleep"), patch.object(p, "pypi", side_effect=lambda k: project(k, include_current=False)):
            with self.assertRaises(RuntimeError):
                p.require_published(p.ALL[:-1], p.files())

    def test_live_protection(self):
        reviewer = {"type": "User", "reviewer": {"id": p.OWNER_ID}}
        environment = {"can_admins_bypass": False,
                       "protection_rules": [{"type": "required_reviewers", "reviewers": [reviewer]}]}
        policies = {"total_count": 1, "branch_policies": [{"type": "branch", "name": "main"}]}
        responses = {"": {"visibility": "public"}, "/commits/main": {"sha": "reviewed"},
                     "/branches/main": {"protected": True}, "/environments/pypi-main": environment,
                     "/environments/pypi-main/deployment-branch-policies": policies}
        with patch.dict(p.os.environ, GITHUB_REPOSITORY=p.REPO, GITHUB_REF="refs/heads/main",
                        GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_SHA="reviewed"), \
                patch.object(p, "api", side_effect=responses.__getitem__):
            p.check_live(["main"])
            for obj, field, value in [(responses[""], "visibility", "private"),
                                      (responses["/branches/main"], "protected", False),
                                      (responses["/commits/main"], "sha", "changed"),
                                      (environment, "can_admins_bypass", True),
                                      (environment, "protection_rules", []),
                                      (policies["branch_policies"][0], "type", "tag")]:
                with patch.dict(obj, {field: value}), self.assertRaises(RuntimeError):
                    p.check_live(["main"])
