---
name: ship
description: Open, merge or release a PR, working out what to do from the current branch and any open PR. `/ship merge` also merges once CI passes, without asking.
disable-model-invocation: true
---

# Ship

## Starting point

Work out what to do from the current branch (`git branch --show-current`, empty on a detached HEAD) and any open PR (`gh pr list --head <branch> --state open`):

| Current branch | State | What `/ship` does |
|---|---|---|
| Feature branch | No PR yet | Opens the PR, waits for CI, asks whether to merge |
| Feature branch | PR open | Waits for CI, asks whether to merge |
| `dev` | No release PR yet | Runs release steps 1-2, asks the user to confirm the version, then continues through CI and asks whether to merge |
| `dev` | Release PR open | Waits for CI, asks whether to merge |
| `main` or detached HEAD | Any | Stops and says why |

On a feature branch, follow Pull requests: from step 1 with no PR yet, from step 3 with a PR open. On `dev`, follow Releases: from step 1 with no release PR yet, from step 5 with a release PR open.

## `/ship merge`

The `merge` argument counts as the user having already said "merge": don't ask again once CI passes, and go on to merge. On a release, this includes tagging and publishing. It never skips the version confirmation. If CI fails, stop and report it, as in step 3 of Pull requests.

## Pull requests

Feature PRs go into `dev` and are squash-merged, with GitHub's default commit message: the PR title followed by `(#<pr>)`.

1. Write the PR body: if `mattpocock-skills:pr` is in the available skills, call the Skill tool with it and follow it. When there is an issue, start the body with `Closes #<issue>` and a blank line.

   If the issue has checkboxes under its acceptance criteria (`gh issue view <issue> --json body --jq .body`), end the body with an `## Acceptance criteria` section; without them, leave the section out. Below, "the boxes" means these checkboxes only.
   - Copy each box from the issue, word for word.
   - Tick a box when you can name its evidence: a test, a CI check, or a command from this session and its output. Put the evidence after the box text, following a colon.
   - A box whose evidence is a CI check: leave it unticked with the reason "waiting for CI", and tick it in step 3 once that check passes.
   - Leave the other boxes unticked, each followed by the reason, such as "checked after the next release" or "needs the maintainer".
   - Judge each box against the code as it is now. If `mattpocock-skills:code-review` ran earlier in this session, its Spec report describes the code before the fixes made after it.

   For example, for an issue with three boxes:

   ```
   ## Acceptance criteria

   - [x] `mtg recognize` prints the set code: test_prints_set_code in tests/unit/cli/test_recognize.py
   - [x] The benchmark gives the same results: `mtg benchmark run` passes
   - [ ] The published Docker image prints the set code: checked after the next release
   ```
2. Open the PR against `dev`: always pass `gh pr create --base dev`.
   - Title: a conventional commit, `<type>: <summary> (#<issue>)`, where `<type>` is the branch's type (`fix/211-…` → `fix`), or a Conventional Commits type if the branch has none, and `<issue>` is the issue the PR closes; without an issue, the title ends at the summary.
   - For example: `fix: read the collector number from the right crop (#42)`, or `chore: write the PR body with the pr skill in /ship`.
3. Wait for CI: `gh pr checks <pr> --watch`. This can take several minutes; if no checks are reported yet, wait a few seconds and retry. If a check fails, stop and report the check and the relevant log lines; don't merge and don't start a fix. Once CI passes, tick the boxes left "waiting for CI" whose check passed: write the PR body to a file and run `gh pr edit <pr> --body-file <file>`. If CI passes and the user hasn't already said "merge", ask whether to merge, and stop unless they say yes.
4. `gh pr merge <pr> --squash`
5. `git switch dev && git pull`
6. Delete the branch: `git push origin --delete <branch>`, then `git branch -D <branch>` (`-D` because git doesn't recognize a squash-merged branch as merged). If the branch is checked out in a worktree, run `git worktree remove <path>` first.
7. If the branch name has an issue number, update the issue. GitHub only closes issues for merges into `main`.
   - If the issue has no boxes, close it: `gh issue close <issue> --comment "Done in #<pr>."`, unless the PR body says the work is partial; then leave the issue open and tell the user.
   - Otherwise, read the PR body (`gh pr view <pr> --json body --jq .body`). If it has no `## Acceptance criteria` section, leave the issue open and tell the user the section is missing.
   - On the issue, tick each box that the PR body ticks: a PR line matches the issue line whose text equals the PR line's text before the evidence. In the issue body, change `- [ ]` to `- [x]` on the matching lines only, and leave every other line as it is. Write the body to a file and run `gh issue edit <issue> --body-file <file>`.
   - If every box on the issue is now ticked, close it as above. If any box is still unticked, leave the issue open, and tell the user which boxes remain and why, for example: "#300 stays open: 'The published Docker image prints the set code' is checked after the next release."

## Releases

To open the release PR:

1. `git switch dev && git pull`. Stop if the working tree has uncommitted changes, or if `git log --oneline main..dev` is empty.
2. Choose the version from `git log --oneline main..dev`: minor if there is a `feat` commit or a breaking change, otherwise patch. Never major; `1.0.0` is the user's decision. Tell the user the version and why, and ask them to confirm, for example: "This will release v0.6.0 because of a `feat` commit. Proceed?" Stop unless they say yes: nothing is changed until then, so the version bump in step 3 runs only after it.
3. `uv version --bump <minor|patch>`, then `git add pyproject.toml uv.lock && git commit -m "chore: release v<version>" && git push`
4. `gh pr create --base main --head dev --title "Release v<version>"`, with the output of `git log --oneline main..dev` as the body.
5. Wait for CI as for feature PRs, then give the user the version and the PR link and ask whether to merge.

When the user says yes to merging the release PR, or ran `/ship merge`:

1. `gh pr merge <pr> --merge`: a merge commit, never squash. Don't delete `dev`.
2. Tag the merge commit: `git switch main && git pull && git tag -a v<version> -m v<version> && git push origin v<version>`. A `v*` tag can't be moved or deleted once pushed.
3. `gh release create v<version> --generate-notes`
4. Bring `dev` up to `main`: `git switch dev && git merge --ff-only main && git push`
5. Watch the publish of the Docker image, which the tag started:
   - Find the run: `gh run list --workflow docker.yml --event push --branch v<version> --json databaseId --jq '.[0].databaseId'`. If it isn't listed yet, wait a few seconds and retry.
   - Watch it: `gh run watch <run> --exit-status`. This takes several minutes.
   - If it passes, report the published tags: `ghcr.io/raadon96/mtg-recognition:<version>` and `:latest`.
   - If it fails, report the failing job and step, with the relevant lines of `gh run view <run> --log-failed`, and tell the user they can rerun the publish from the tag: `gh workflow run docker.yml --ref v<version> -f tag=v<version>`. Don't start a fix.
