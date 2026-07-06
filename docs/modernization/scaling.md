# Auto-QChem+ — Scaling Design: read/browse/analytics for 58k → 1M

This is the implementation spec for making the read paths (browse, molecule
detail, analytics, structure rendering) scale from the current ~100-molecule
demo dataset to the **58,261-molecule legacy corpus** and the roadmap's
eventual **~1M molecules**.

It folds two things into one problem:

- **The HF-Space symptoms** (thumbnails don't render, analytics/substructure
  return nothing) — diagnosed as the free CPU tier being rate-limited by ~60
  concurrent SVG renders + CPU-heavy live analytics, *not* a code bug (the same
  code works locally).
- **The legacy import** (58k molecules from the live Mongo, via the already-built
  `LegacyMongoImporter`).

They are the same problem: **the read paths do work proportional to the whole
dataset.** Fix that and the free-tier symptoms disappear as a side effect, and
the import lands on infrastructure that can hold it.

---

## 0. The one principle

**No request may do work proportional to the whole corpus.** Every read is
`O(page)` or `O(selection)`, never `O(N)`.

Today the app violates this three ways:

| Path | Today | Cost at 58k / 1M |
|---|---|---|
| `GET /dataset/molecules` | returns **all** rows; browser filters client-side | tens of MB JSON; browser stalls |
| `GET /analytics/dataset` | builds a feature matrix over the **whole** set, live UMAP | infeasible on any hardware |
| `Services` boot | `hydrate()` loads the **entire** corpus into RAM dicts | unbounded memory |

The core shift: the in-memory `Services` dicts stop being *"the dataset"* and
become **session / interactive state only** (what a user has added or is actively
computing). The **corpus** lives in Postgres and is *queried*, never loaded.

```
            TODAY (breaks at scale)          TARGET (bounded per request)
browse      load all → filter in browser     keyset-paginated SQL, 50/page
analytics   matrix over all N, live UMAP      over a capped SELECTION, cached
render      RDKit per request                 content-addressed SVG cache
memory      hydrate all N on boot             session working-set only; corpus queried
```

---

## 1. Storage & indices (foundation)

Postgres stays authoritative (`persistence/store.py`, `models.py`). Add the
indices that make pagination and filtering cheap:

- `molecule(created_at, id)` — stable **keyset** ordering (add `created_at` if absent)
- `molecule(formula)`, index on `canonical_smiles` — formula / text filters
- `molecule_tag(tag_id, molecule_id)` — tag filter (join table exists)
- `descriptor(name, scope)`, `descriptor(conformer_id)` — feature lookups

**Substructure / similarity at scale** is the one thing plain SQL can't do:

- **Postgres (prod):** enable the **RDKit cartridge** (`mol` / `bfp` types +
  GIST fingerprint indices). This is the only way to run SMARTS / similarity
  search over 1M in-DB.
- **SQLite (dev):** keep the current app-side RDKit filter, but bounded to a
  candidate page — never the full set.

---

## 2. Paginated, indexed browse API

Replace "return everything" with keyset pagination + server-side filters:

```
GET /dataset/molecules?tag=&formula=&q=&substructure=&sort=created&limit=50&cursor=<opaque>
 → { items: [ …50 rows… ], next_cursor, total_estimate }
```

- **Keyset, not OFFSET** — `WHERE (created_at, id) < :cursor ORDER BY created_at DESC, id DESC LIMIT 50`.
  OFFSET degrades linearly at 1M; keyset stays flat.
- **Approximate counts** — exact `COUNT(*)` over 1M is slow. Show
  *"showing 50 of ~58,000"* from `pg_class.reltuples`; compute an exact count
  only once a filter narrows the result enough.
- **Substructure** — the cartridge GIST index (Postgres), or on SQLite a
  two-stage filter (cheap prefilter → RDKit-check the current page only).
- **Frontend** — infinite-scroll / paged grid; mount thumbnails only for the
  current page (today `react_app.html` renders `shown.slice(0, 60)` — up to 60
  concurrent `/molecules/{ik}/svg` requests, which is what the free tier
  rate-limits).

---

## 3. SVG render cache

`GET /molecules/{ik}/svg` renders with RDKit on every hit. Add a
**content-addressed cache**:

- key = `hash(canonical_smiles + render_opts)` → cached SVG bytes in the blob
  store (FS / S3) or a `molecule_svg` cache table. **Render once**, serve bytes
  thereafter.
- Long-lived immutable HTTP cache headers so the browser / CDN never re-request.
- `loading="lazy"` on `<img>` + render only the visible page.

Pagination + SVG cache + lazy loading **is** the "free-tier fix" for #4 — but it
is also the same code that makes 1M viable. Nothing here is throwaway.

---

## 4. Analytics over a *selection*, not the corpus

You do not interactively UMAP 58k unlabeled points — it is infeasible *and*
meaningless. Redesign around a bounded selection:

- **Selection-scoped** — analytics runs on a tag, a filter result, a project, or
  a user-picked subset, **capped** (e.g. ≤ 5k) with explicit sampling above the
  cap (*"analyzing a 5,000-molecule sample of 58,000"*). "Analyze this selection"
  becomes a deliberate action, not "analyze everything."
- **Wide feature table** — pivoting descriptor rows per molecule is the slow
  part. Add a precomputed **one-row-per-(molecule, method)** feature table (or
  materialized view), refreshed on write / import. Analytics reads it directly
  instead of pivoting millions of `descriptor` rows live.
- **Cache embeddings** — for standing datasets (the legacy corpus, a tag),
  precompute UMAP / clustering offline and cache by `(selection, params)`.
  Correlation is cheap and can run over a sample on demand.

Analytics request = read wide-table rows for the selection (≤ cap) → compute or
serve cached → return. Bounded.

---

## 5. Import driver for 58k (without blowing up memory)

`LegacyMongoImporter.import_tag` currently imports into in-memory `Services`. For
the full corpus, stream **straight into the store**:

- A migration driver iterating all 131 tags / 58k molecules, writing directly via
  `SqlStore.upsert_molecule` + `record_calculation` (descriptors + geometry),
  **committing in batches** (~500) with **checkpointing / resume** (same pattern
  as `scripts/build_acids_dataset.py`).
- **Never** `hydrate()` the corpus. The app boots and *queries*; it does not load
  58k into RAM.
- Build the **wide feature table + SVG cache during / after import**, so browse
  and analytics are fast the moment the data lands.
- Scale reality: 58k × (global + atomic descriptors) is a few million
  `descriptor` rows — comfortable for Postgres with §1's indices; the wide table
  keeps analytics off that row count.

This fits the **retire-don't-rotate** cutover: import legacy into the new stack,
run in parallel, decommission the old Mongo box at public launch.

---

## 6. The working-set boundary (the crux)

- `Services`' in-memory dicts (`_molecules`, `_descriptors`, `_conformers`,
  `_jobs`…) become **session / interactive state only** — molecules a user added
  or is actively computing.
- Corpus reads (browse, detail, analytics, svg) go through a thin **repository
  layer** on `SqlStore`:

  ```
  list_molecules(filters, cursor, limit) -> (rows, next_cursor)
  count_estimate(filters)                -> int
  get_molecule(inchikey)                 -> row | None
  feature_rows(selection, cap)           -> wide feature matrix
  ```

- `hydrate()` on boot loads only in-flight jobs + the caller's session — not the
  corpus.

This single decoupling is what lets one codebase serve 100 or 1M: bounded work,
bounded memory.

---

## 7. Sequencing

| Phase | Work | Fixes |
|---|---|---|
| **1** | Repository layer on `SqlStore` (paginated `list_molecules` + `count_estimate` + `feature_rows`), added alongside — no behavior change yet | foundation |
| **2** | `/dataset/molecules` + browser UI → keyset pagination + lazy thumbnails + SVG cache | **#4 symptoms, at any size** |
| **3** | Wide feature table + analytics-over-selection (cap / sample) | analytics at scale |
| **4** | Decouple `Services` dicts from the corpus (session-only; corpus via repository) | memory at scale |
| **5** | Import driver → stream legacy 58k into Postgres (+ feature table + SVG cache) | **#5** |
| **6** | (Postgres prod) RDKit cartridge for substructure / similarity | 1M search |

Phases 1–2 alone make the current HF demo work *and* are the real infrastructure
— nothing thrown away. 3–4 are the scale core. 5 is the import. 6 is the 1M
polish.

---

## 8. Non-goals (deliberately out of scope)

- **Distributed / sharded storage** — a single Postgres with these indices
  handles low-millions fine; revisit only past ~10M.
- **Live analytics over the entire 1M** — always a selection or sample, by design.
- **Per-request exact counts** at 1M — estimates unless a filter narrows it.

---

## 9. Relationship to the other public-launch work

This precedes the per-user-HPC and moderation tracks:

- **Per-user HPC** (users bring their own Hoffman2 / cluster credentials so no one
  runs jobs under the maintainer's account) adds *who* may compute.
- **Admin-moderated sharing** (a user's project/dataset enters a pending-publish
  queue for admin approval) adds *who* may write to the shared corpus.

Both add gating on *writes* and *compute*. This document scales *reads* — the part
every user hits on page load — which must come first.
