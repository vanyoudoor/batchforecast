# Release checklist for maintainers

These checks do not publish anything. Do not use a compatibility runner's
raw binary as a release wheel.

1. Freeze a reviewed revision. Confirm the version in all seven projects
   and in the main project's dependency pins and extras. Check the change
   log, project URLs, licenses, modified-file notices and availability of
   the exact Eigen archive. Obtain distribution approval for both source
   and binaries. Do not expose the repository before reviewing its history.
2. Run the full [platform matrix](compatibility.md) on that revision.
   Review all four profiles per job, including skips and numerical checks.
3. From a clean export, build the seven sdists with isolated PEP 517 builds,
   then build wheels from those sdists. Use a Linux x86-64 toolchain
   targeting glibc 2.34 or older, standard CPython 3.12–3.14, and the
   verified Eigen headers. Run `auditwheel show` and `auditwheel repair
   --plat manylinux_2_34_x86_64` on each native wheel. Review the actual
   header sets, linked libraries, build paths and redistribution terms.
4. Stage **only** the seven sdists, five pure wheels and six repaired
   native wheels in an empty directory. Run from the reviewed checkout:

   ```bash
   python -m twine check --strict dist/*
   python -I .github/scripts/check_release.py dist > SHA256SUMS
   (cd dist && sha256sum -c ../SHA256SUMS)
   ```

   Check the exit status of each command. Preserve the manifest separately
   with the commit ID, build logs and test results. Reinstall from the
   staged files in fresh environments for each Python and profile,
   resolve extras by package name, run dependency checks, installed tests
   and examples. Any changed file requires a new manifest and verification.
5. **Separate approval required.** Confirm PyPI project ownership or set up
   [pending Trusted Publishers](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   for all names. A missing project page is not a reservation. Bind the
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
