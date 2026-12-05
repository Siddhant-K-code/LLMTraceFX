# Releasing

Publishing a GitHub release for a tag `vX.Y.Z` runs two workflows:

- `publish.yml` builds the sdist and wheel from the tag, checks them (version
  matches the tag, `twine check --strict`, package data and the bootstrap
  script are in the wheel, the wheel installs and imports), and uploads them to
  [PyPI](https://pypi.org/project/llmtracefx/) with trusted publishing. It then
  moves the floating major tag (`v1` for 1.x) to the release commit, so
  `uses: Siddhant-K-code/LLMTraceFX@v1` gets the latest 1.x. The major tag only
  moves for the highest `vMAJOR.Y.Z` tag and never for a prerelease.
- `deploy-space.yml` waits for the wheel to be on PyPI, then uploads
  `spaces/evidence-viewer/` to the Hugging Face Space with `requirements.txt`
  rewritten to the wheel's direct URL and sha256
  (`llmtracefx @ https://files.pythonhosted.org/...whl#sha256=...`). pip then
  reads no index, so a Space builder with a stale PyPI mirror still finds the
  new release.

Both workflows also run from the Actions tab (`workflow_dispatch`) with an
existing tag, for example to publish a release made before they existed or to
retry a failed run. PyPI never accepts the same file twice, so republishing a
version that is already uploaded fails without changing anything.

The tag must match `version` in `pyproject.toml`, or the publish fails before
anything is uploaded.

## Cadence

Releases are batched. `main` ships once a week, or sooner when a roadmap
milestone lands, not after every merge. A batched release bumps the minor
version (`1.64.0` to `1.65.0`), and its notes group the changes by area. A
week where only tests, CI or the lockfile changed has no release, since none
of those reach users.

A release outside that cadence is only for:

- a regression in the latest release, or
- a security fix.

It bumps the patch version (`1.64.0` to `1.64.1`). If everything unreleased on
`main` is ready to ship, cut the next minor release early instead. Otherwise
ship the fix alone from a release branch, as in
[Hotfix from a release branch](#hotfix-from-a-release-branch).

## One-time setup

### PyPI

1. On PyPI, open
   [Publishing](https://pypi.org/manage/account/publishing/) and add a pending
   trusted publisher with these values:

   | Field | Value |
   | --- | --- |
   | PyPI project name | `llmtracefx` |
   | Owner | `Siddhant-K-code` |
   | Repository name | `LLMTraceFX` |
   | Workflow name | `publish.yml` |
   | Environment name | `pypi` |

   The first successful upload creates the project and turns the pending
   publisher into a normal one.
2. In the repository settings, create an environment named `pypi`. Adding
   required reviewers there makes every upload wait for approval. If you limit
   its deployment refs, allow tags matching `v*` and `main`, since release runs
   use the tag and manual runs use the branch they start from.

No PyPI token is stored. Only the `publish` job can request an OIDC token, and
PyPI accepts it only from `publish.yml` in the `pypi` environment.

### Hugging Face Space

1. Create a Hugging Face access token with write access (a classic write token,
   or a fine-grained token that can create and write Spaces in the target
   namespace).
2. Add it as the repository secret `HF_TOKEN`.
3. Add the repository variable `HF_SPACE` with the Space id, for example
   `Siddhant-K-code/llmtracefx-evidence-viewer`.

The workflow creates the Space (Gradio SDK) if it does not exist. If either
`HF_TOKEN` or `HF_SPACE` is missing, the deploy is skipped with a notice and the
run still succeeds.

Hardware is never changed. The viewer runs on ZeroGPU, which is what free
accounts get for Gradio Spaces: `app.py` defines one `@spaces.GPU` function so
ZeroGPU starts the app, and never calls it, so no GPU quota is used. The viewer
also runs on CPU hardware. After each upload, a paused Space is restarted; if
the restart fails, the run prints a warning and still succeeds.

Free accounts can get HTTP 402 when the API creates a Space. In that case,
create it by hand first with the Gradio SDK.

## Cutting a release

1. Bump the version in three places and merge to `main`:
   - `version` in `pyproject.toml`.
   - The `version` line of the `name = "llmtracefx"` package entry in
     `uv.lock`. Edit it by hand. Do not run `uv lock`, which rewrites
     `revision = 5`. If this line is stale, `uv sync --locked` in
     `publish.yml` fails and nothing is published.
   - The five `llmtracefx-X.Y.Z-py3-none-any.whl` filenames in
     `docs/VLLM_KV_TRUTH_RUNBOOK.md`.
2. Draft the notes from the commits since the last tag:

   ```console
   uv run python scripts/release_notes.py > notes.md
   ```

   The script skips the `Release X.Y.Z` commits, groups the rest by area
   (the area whose source files a commit changes most), lists dependency
   bumps apart, and ends with the upgrade command. Read the draft, merge the
   bullets of multi-part work, and add an upgrade note for any change to
   behavior, output or exit codes.
3. Create a GitHub release with a new tag `vX.Y.Z` on that commit and publish
   it:

   ```console
   gh release create vX.Y.Z --target <sha> --title vX.Y.Z --notes-file notes.md
   ```

4. Check the "Publish to PyPI" and "Deploy Space" runs.

To publish an existing release, run "Publish to PyPI" and then "Deploy Space"
from the Actions tab with its tag.

`spaces/evidence-viewer/requirements.txt` in the repository installs from a
release tag on GitHub so the Space runs locally before a PyPI upload. The
deploy replaces that line, so it does not need bumping for each release.

### Hotfix from a release branch

When `main` holds unreleased changes that are not ready, ship a regression or
security fix alone:

1. Merge the fix to `main` as usual.
2. Create a branch from the release tag and push it:

   ```console
   git switch -c release/X.Y vX.Y.Z
   git push -u origin release/X.Y
   ```

3. Open a PR into `release/X.Y` that cherry-picks the fix
   (`git cherry-pick -x <sha>`) and keeps its title. CI runs on it like any
   PR. Merge it.
4. Bump to `X.Y.(Z+1)` in the three places above with a `Release X.Y.(Z+1)`
   PR into `release/X.Y`, and merge it.
5. Fetch, draft the notes (the range starts at `vX.Y.Z`), and release from
   the branch:

   ```console
   git fetch origin
   uv run python scripts/release_notes.py --until origin/release/X.Y > notes.md
   gh release create vX.Y.Z+1 --target release/X.Y --title vX.Y.Z+1 --notes-file notes.md
   ```

   Here `vX.Y.Z+1` stands for the patch tag, for example `v1.64.1`.

`publish.yml` builds from the tag, so the commit does not have to be on
`main`. The `v1` tag moves only when the hotfix is the highest 1.x release.
