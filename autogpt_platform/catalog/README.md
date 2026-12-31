# Skills catalog

The complete skill packages and the whole marketplace expert roster the AutoGPT
Platform publishes as platform-authored listings. `catalog.yml` describes each
package; `experts/<key>.yml` defines each expert (persona, voice, day-one rows,
preloads, routines and the ordered skills it bundles); `release.json` lists the
executable files and what is retired. The database is the serving copy of a
published release.

## Layout

```
catalog.yml            what gets published, with categories and provenance
experts/<key>.yml      one marketplace expert: persona, voice, routines, bundled skills
release.json           executable files, retired skills and experts, provenance
skills/<slug>/SKILL.md the skill itself: frontmatter + instructions
skills/<slug>/...      supporting docs the instructions reference
skills/<slug>/LICENSE  upstream licence, for vendored skills
tools/vendor.py        pulls a skill from a public GitHub repo into skills/
tools/release.py       checks release.json against the files and git
tools/check.py         validates skills and expert files the way the platform will
```

A skill's folder name, its `catalog.yml` slug and the `name` in its frontmatter must
all match. The SKILL.md format is the one the platform uses everywhere: YAML
frontmatter with `name`, `description` and optional `triggers`, then markdown.

## Adding a skill we wrote

1. Create `skills/<slug>/SKILL.md`.
2. Add an entry to `catalog.yml` with `source: platform`.
3. Add the slug to the `skills` list of the appropriate `experts/<key>.yml`, if applicable.
4. List any executable file in `release.json` (see below), and open a PR.

## Adding a skill from an open-source repo

1. Check the upstream licence allows redistribution. MIT and Apache-2.0 do.
2. Add an entry to `catalog.yml` with `source: owner/repo/path/to/skill` and `license`.
3. Run `GITHUB_TOKEN=$(gh auth token) python tools/vendor.py <slug>`.
4. Read the result. The script drops upstream eval fixtures, hidden files, sponsored
   tool tables and links into folders it did not copy, and records the source repo,
   URL and commit in the frontmatter. Anything else that does not fit our product
   gets edited by hand.
5. Add any intended expert assignment to `experts/<key>.yml`, list any executable
   file in `release.json` (see below), and open a PR.

Re-running the script on a slug refreshes it from upstream HEAD and overwrites any
hand edits, so keep those minimal or upstream them.

## Executable files

An executable file in a package needs two things, and CI fails when they disagree: the executable bit in git (`git update-index --chmod=+x <file>`) and an
entry in `executable_files` in `release.json`, written by hand as `<slug>/<path>`.
The publisher reads the list, because file modes are lost on Windows and in images
built there.

## Retiring a skill

Delete its folder and its `catalog.yml` entry, remove it from every expert's `skills`
and its files from `executable_files`, and add its slug to `retirements` in
`release.json`. CI fails when a package or an expert file is removed without being
listed as retired.

## Editing an expert

Each marketplace expert is one file, `experts/<key>.yml`. The file name is the
permanent key; the `key` field inside must match it, and a display-name change
never renames the key. The file holds every field the platform shows or runs:
`key`, `name`, `role`, `job_title`, `tagline`, `avatar_url`, `categories`, `bio`,
`identity`, `voice_preferences`, `voice_samples`, `boundaries`, `day_one`,
`preloads`, `routines` and the ordered `skills` it bundles, plus the optional
`status` and `access_flag` described below. See
[the release contract](RELEASE.md) for the exact schema. Edit the file and open a
PR. To retire an expert, delete its file and add its key to `retired_experts` in
`release.json`.

## Drafts and access flags

Two optional fields decide who sees an expert. Each publish writes them onto the
template, and an expert someone already hired keeps working whatever they say.
Signed-out visitors, agpt.co included, see neither kind.

- **Ship a draft:** set `status: draft`. Only users the `expert-drafts` PostHog
  flag is on for (staff) see the expert in the marketplace, on the team page, in
  onboarding and in Otto, or can hire it. A draft may preload a workflow that has
  no official store listing yet, which the publish skips with a warning, and it
  needs no avatar identity. The style eval leaves drafts out, so add the draft's
  style-eval fixture only when it launches.
- **Limit an expert to a cohort:** set `access_flag: <key>` to a boolean PostHog
  flag. Only users that flag is on for see or hire the expert. Create the flag in
  PostHog first: a flag that does not exist, or is not boolean, is off for
  everyone.
- **Launch:** remove `status` (or set it to `live`) and `access_flag`. A draft
  first needs its managed avatar identity
  ([AVATARS.md](../backend/backend/api/features/experts/AVATARS.md)) and its
  style-eval fixture
  ([fixtures/](../backend/backend/copilot/eval/style/fixtures/)), or backend CI
  fails. The next deploy shows the expert to everyone.

## Checks

`python tools/check.py` validates the catalog the way the platform will:
slugs match folder and frontmatter names, categories are canonical, package files
stay within the platform's caps, nothing is hidden, and no markdown links out of
its skill folder. It also validates every `experts/<key>.yml`: required fields and
types, day-one limits, unique routine keys and preload slugs, canonical categories,
bundled skills that exist in the catalog, the key matching the file name, and no
two experts sharing a display name. The `Skills Catalog CI` workflow
(`.github/workflows/platform-catalog-ci.yml`) runs it on every PR that touches
this folder, and backend CI loads the catalog with the publisher's own checks.

`python tools/release.py check` checks that `release.json` has the right fields, that
`executable_files` matches the executable bits git records, and that nothing retired
is still in the catalog. With `--base <commit>`, as CI runs it, it also checks that
every package and expert file removed since that commit is retired.
`python -m unittest discover -s tools -p test_release.py` tests those checks.

A package's version is the hash of its exact bytes. Text files are checked out with
LF endings; do not build an upload by converting line endings.

## Publishing

Merging a change to this folder on `dev` publishes it to dev and production within
minutes, without a deploy or a release (`.github/workflows/platform-skills-catalog-auto-publish.yml`).
Each environment's own code runs the publish: dev's code on dev, and on production
the commit of its newest deploy, a release or a deploy run from master or dev.
Every publish reads `dev`'s newest catalog
when it starts, so one that runs late never puts an older catalog back. Deploys
publish too, after their migrations: a merge that also changes code reaches dev
through the deploy it starts, a production release publishes `dev`'s catalog so
it never rolls a published change back, and a dev deploy started by hand
publishes the catalog at the commit it deploys.

A new expert-file field that production's code doesn't know yet fails
production's checks and changes nothing there until the release that brings the
code. Older code ignores new fields in `catalog.yml` and skill frontmatter and
publishes the rest, so release the code for any new field before the catalog
uses it: production gets catalog changes on merge, but code only at a release.

- New or changed packages become immutable, content-addressed marketplace
  versions. An unchanged package is a no-op.
- Expert templates are upserted by key from `experts/<key>.yml`. Keys listed in
  `retired_experts` are archived.
- Users' installed copies catch up lazily. An unedited copy is replaced with the
  new version; an edited copy is three-way merged against the version it was
  installed from, with the user's side winning conflicts.

To publish a local checkout, pass its catalog folder to `publish-skills-catalog
--path` or set `SKILLS_CATALOG_PATH`. The release log records its commit, so in a git
checkout the publisher refuses uncommitted changes under that folder, ignored files
included. Commit, stash or delete them first.

The publisher fails closed on any release schema it does not recognise.
`release.json` contains no user or organisation IDs and no personal skill data.

See [the release contract](RELEASE.md) for the exact format and baseline provenance.
