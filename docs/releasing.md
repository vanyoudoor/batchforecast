# Release checklist for maintainers

> **Historical workflow note:** The `0.5.1` manifest (`.github/releases/0.5.1.sha256`), `.github/scripts/check_release.py`, `.github/scripts/publish.py`, and `.github/workflows/publish.yml` are locked strictly to the historical `v0.5.1` tag and its already-published seven-package release files. Do **not** modify or run them for the current six-package development tree (`batchforecast-models`); any future release must be separately authorized, version-bumped, and reconfigured for six distributions.

These checks do not publish anything. Do not use a compatibility runner's
raw binary as a release wheel.

1. Freeze a reviewed revision. Confirm the version in all six projects
   and in the main project's dependency pins and extras (`models`, plus
   compatibility aliases `ets`, `arima`, `theta` pointing to
   `batchforecast-models`). Check the change
   log, project URLs, licenses, modified-file notices and availability of
   the exact Eigen archive. Obtain distribution approval for both source
   and binaries. Do not expose the repository before reviewing its history.
2. Run the primary [platform matrix](compatibility.md) on that revision.
   Review both profiles (`base` and `full`) per job, including zero skips
   in `full` and numerical checks.
3. From a clean export, build the six sdists with isolated PEP 517 builds,
   then build wheels from those sdists. Use a Linux x86-64 toolchain
   targeting glibc 2.34 or older, standard CPython 3.12–3.14, and the
   verified Eigen headers. Run `auditwheel show` and `auditwheel repair
   --plat manylinux_2_34_x86_64` on each `batchforecast-models` wheel.
   Review the actual header sets, linked libraries, build paths and
   redistribution terms for all three compiled extensions (`ets`, `arima`, `theta`).
4. Stage **only** the six sdists, five pure wheels and three repaired
   `batchforecast-models` wheels in an empty directory, run `twine check --strict dist/*`,
   and verify a newly reviewed manifest matching the new version (do **not**
   run the historical `0.5.1` `check_release.py` script against the six-package tree).
   Preserve the manifest separately
   with the commit ID, build logs and test results. Reinstall from the
   staged files in fresh environments for each Python and profile,
   resolve extras by package name, run dependency checks, installed tests
   and examples. Any changed file requires a new manifest and verification.
5. **Separate approval required.** Confirm PyPI project ownership or set up
   [pending Trusted Publishers](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   for the selected batch. A missing project page is not a reservation. Bind the
   intended owner, repository, exact publishing workflow filename and
   protected environment. Only the reviewed publishing job should receive
   `id-token: write`; never use it for builds or pull requests. Use
   protected refs, required reviewers and commit-pinned actions. Verify
   the approved digest list again, without rebuilding or executing the
   artifacts. Publish standalone packages first and the main package last.
   If interrupted, compare existing filenames and hashes before resuming;
   never overwrite a version or silently skip conflicts.
6. After publication verify downloads against the manifest, test clean
   index-only installs, and link the exact revision and release notes.
   If reducing scope, prepare and review a separate candidate rather than
   dropping files from this one: update extras, documentation and checks.

## Manual workflow for 0.5.1

Use **Publish reviewed distributions** (`.github/workflows/publish.yml`)
on `main`. Neither a push, a tag nor a GitHub Release triggers it. The
default `dry-run` validates the existing Release and checks PyPI without
an environment, OIDC permission or upload. It does not test authentication.

The trusted input is the reviewed manifest `.github/releases/0.5.1.sha256`,
not the checksum file downloaded with the assets. The workflow pins the
tag commit, release ID, manifest digest and exact filenames. It does not
build or install any packages. A new version needs a new review and pins.

### First publication

Create pending GitHub publishers on PyPI for each project in the next
batch. Use owner `vanyoudoor`, repository `batchforecast`, filename
`publish.yml`, and the exact environment in this table. Do not remove an
existing pending entry for the main project between batches.

| Batch | PyPI project | GitHub environment |
|---|---|---|
| foundations | batchforecast-series-plan | pypi-series-plan |
| foundations | batchforecast-baselines | pypi-baselines |
| metrics | batchforecast-calibration | pypi-calibration |
| metrics | batchforecast-eval | pypi-eval |
| native | batchforecast-ets | pypi-ets |
| native | batchforecast-arima | pypi-arima |
| main | batchforecast | pypi-main |

Run the batches in order, verifying each before configuring the next.
Use `all` for live publication only when every publisher is registered.
The main package is staged only after PyPI reports the exact approved
files and digests for all six standalone projects.

### Live gates

1. Obtain separate approval to make the repository public and to publish
   to PyPI. Check that public visibility, protected `main`, and all
   environment rules are in effect. Each environment must allow only the
   `main` branch (not tags), require the repository owner as a reviewer,
   and disallow administrator bypass. A sole owner approving their own
   deployment is a manual checkpoint, not independent review.
2. Review the workflow, pinned actions and release files. Set repository
   variable `PYPI_APPROVED_SHA` to the exact full reviewed `main` SHA only
   for the authorized release window. No PyPI token is needed.
3. As the owner, dispatch `publish` on `main` with the intended batch and
   the exact confirmation `PUBLISH 0.5.1`. Review each environment request.
   The workflow checks the selected files again just before upload.
4. Clear the variable immediately after the window, even on failure.
   Verify the index-only installation separately. A matching complete
   project is a no-op. If a run stops partway through a project, investigate
   manually: an occupied name, missing files in an existing release, hash
   conflicts and yanked files are not automatically skipped or replaced.
