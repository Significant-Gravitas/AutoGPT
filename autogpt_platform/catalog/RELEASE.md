# Catalogue release contract

`release.json` holds what the catalogue's files cannot say themselves: which files
are executable and what is retired. The packages are the entries in `catalog.yml`
with their folders in `skills/`, and the roster is the files in `experts/`.
`release.json` is not a record that an environment has applied the release. Merging
a change to this folder on `dev` publishes it to dev and production (see the README's
Publishing section). Validation in this folder neither connects to a database nor
publishes a release.

## Schema version 3

`release.json` has exactly these top-level keys: `schema_version`, `release_key`,
`provenance`, `executable_files`, `retirements`, `retired_experts`. The catalogue's
check rejects any other key.

- `schema_version`: integer `3`. The backend publisher also accepts schema 2, whose
  manifest carries its own hashes, so an older commit can still be published.
- `release_key`: lowercase kebab-case identifier for this reviewed release.
- `provenance`: source and review information. It does not grant write authority.
- `executable_files`: sorted array of every executable package file, as
  `<slug>/<path>`. It is maintained by hand and must equal the files under `skills/`
  that git records with mode `100755`.
- `retirements`: sorted array of explicitly retired slugs. A retired slug cannot
  also be active or assigned. Absence from the catalogue does not authorize deletion.
- `retired_experts`: sorted array of explicitly retired expert keys. A retired key
  cannot also have a file in `experts/`. The publisher archives these templates in every
  environment. Absence from `experts/` does not authorize archiving.

Package paths use `/` and cannot be hidden or traverse upward. Symlinks are rejected.

The publisher computes everything else from the files. A package's version is a
SHA-256 over the path, exact bytes and executable flag of every file in its folder,
so it changes when any of them does, and it has no timestamp, environment identifier
or dependency on the commit. The release log records the commit and a hash of the
whole release.

## Expert files

Each expert is one YAML file, `experts/<key>.yml`, with all of these fields
except the optional ones, and no others:

| Field | Type and limits |
| --- | --- |
| `key` | `^[a-z0-9][a-z0-9-]{0,63}$`; must equal the file name |
| `name` | display name, non-empty; unique across experts, case-insensitive |
| `role`, `job_title`, `tagline` | non-empty strings |
| `avatar_url` | string or null |
| `categories` | non-empty list from `marketing`, `sales`, `finance`, `support`, `operations`, `research`, `content`, `development` |
| `bio`, `identity` | non-empty strings |
| `voice_preferences` | string, may be empty |
| `voice_samples` | list of `{label, text}` |
| `boundaries` | string |
| `day_one` | at most 3 items of `{title, description, timing}`; title 1-80 chars, description at most 240, timing at most 40 |
| `preloads` | list of `{slug, cron}`; cron is a string or null; slugs unique |
| `routines` | list of `{key, title, prompt, crons, asks, session_mode}`; `key` uses the same pattern as expert keys and is unique; `crons` and `asks` are lists of strings; `session_mode` is `THREAD` or `FRESH` |
| `skills` | ordered list of unique catalogue package slugs |
| `status` | optional; `live` (the default) or `draft`, which only staff see |
| `access_flag` | optional; a PostHog flag key (letters, digits, `-` and `_`) or null; only users that flag is on for see the expert |

`python tools/check.py` enforces this schema. The check also refuses
roster text that tells an expert to wait for its owner's yes or approval before
acting: the platform holds outward steps for approval itself, so the roster says
what the expert does and who decides, never when to ask.

## Editing and checking

After deliberately editing packages, their metadata or expert files:

```sh
python tools/check.py
python tools/release.py check
python -m unittest discover -s tools -p "test_*.py"
```

A changed release should carry its own release key; an applied key must never be
repurposed for different content.

## Publishing

`publish-skills-catalog` publishes this folder whenever it changes on `dev`, and
again on every deploy:

- New or changed packages become immutable, content-addressed marketplace
  versions.
- Expert templates are upserted by key. Keys in `retired_experts` are archived.
- Users' installed copies catch up lazily: unedited copies are replaced, and
  edited copies are three-way merged with the user's side winning conflicts.

The catalogue cannot prove that a database write is safe. The publisher must
reject unexpected state, constrain its writes to platform-authored records and
preserve customers' edits.

## Baseline provenance

The first release was `catalogue-baseline-2026-09-25` (schema 1):

| Scope | Preserved value |
| --- | --- |
| Source packages | Catalogue commit `c0237abc5a3503b1bb62d3422704132176305847` |
| Complete packages | 338 |
| Files | 435: 338 `SKILL.md` files and 97 companion files |
| Marketplace experts | 32 |
| Ordered skill assignments | 321 |
| Retirements | 0 |

All 435 package file SHA-256 values and modes and the `catalog.yml` SHA-256 were
checked against the recorded archive successfully imported into production on
25 September 2026. Expert assignments came from the read-only production snapshot
at 16:38:17.985323 UTC that day; its SHA-256 is recorded under `provenance` for audit.
No database row IDs, user data, credentials or customer skill files are included.

The schema 2 release, `catalogue-experts-2026-09-26`, keeps those 338 packages
and the same 321 ordered assignments byte for byte, and moves the full expert
definitions into `experts/<key>.yml`. They were generated from the AutoGPT
backend's Python roster. It retires the `blake` expert, whose template was folded
into Max, and retires no packages.
