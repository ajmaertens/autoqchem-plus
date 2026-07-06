# Auto-QChem+ — Admin-moderated dataset sharing

This is the implementation spec for the third public-launch gate: **nothing enters
the shared, canonical dataset without admin approval.** A public user can compute
their own molecules and keep them private; contributing them to the corpus that
everyone browses/analyzes/trains on goes through a moderation queue the admin
controls.

Grounded in the current code:

- `Services.add_molecule(payload)` — writes straight into the **global** `_molecules`
  (and the store), tagged. Every add is immediately part of the browsable corpus.
  There's no contributor and no gate — that's the hole to close.
- Projects (`create_project(owner, name, is_public)`) already have
  `owner` / `is_public` / `shared_with` / `molecules` + read/write access control.
- `Services.is_admin(user)` (from `AQP_ADMIN_USERS` / `AQP_ADMIN`) already exists
  (the molecule-delete gate).
- `browse_molecules_page(...)` (scaling P1–P4) is the single read path for the
  corpus — the natural place to enforce a visibility filter.

---

## 0. Principle

**The canonical corpus is append-only-by-approval.** A user's own molecules are
theirs to add, compute, and keep private. They become part of the *shared* dataset
— the one `browse` / analytics / models see for everyone — only when an admin
approves a contribution. Rejection never destroys the contributor's data; it just
doesn't promote it.

---

## 1. Molecule visibility + contributor

Two new fields on a molecule (payload + a store column, defaulting for existing rows):

```
visibility   "public" | "private"      -- public = in the canonical corpus
contributor  <username> | null         -- who staged it (null for seeded/imported)
```

- **Seeded + imported** molecules (the 100 acids, the legacy 58k) → `public`,
  `contributor=null`. They are the canonical set from day one.
- **`add_molecule` by a logged-in user** → `private`, `contributor=<user>`. It's
  staged in that user's space, not the shared corpus.
- **Anonymous / dev writes** (offline demo, `AQP_ADMIN` boxes) → `public`, as today
  — moderation only bites when there are real users.

`browse_molecules_page` gains a `viewer`/`scope` argument:

- default (**shared corpus**) → `WHERE visibility = 'public'`
- a signed-in contributor's **"My contributions"** → `public` ∪ their own `private`

So analytics, export, and model training — which all run over a browsed selection —
operate on the canonical set unless a contributor explicitly scopes to their own.
The scaling repository already filters + paginates; visibility is one more predicate
(indexed alongside the P1 indices).

---

## 2. The submission (moderation request)

A durable, per-user record — persisted like projects/campaigns (`put_state`):

```
Submission
  id, submitter, created_at
  kind          "project" | "tag" | "molecules"
  ref           project id | tag name | [inchikeys]
  proposed_tag  the tag the molecules get in the corpus on approval
  note          submitter's context
  status        "pending" | "approved" | "rejected"
  reviewed_by, reviewed_at, decision_note
```

A contributor **requests to publish** a project, a tag of their private molecules,
or an explicit set. That freezes the referenced private molecules into one pending
submission. They may **withdraw** it while `pending`.

---

## 3. What approval does

**Approve** (admin, with a target tag): flip the submission's molecules from
`private` → `public`, apply `proposed_tag`, and stamp provenance
(`contributor`, `reviewed_by`, `reviewed_at`). They now appear in the shared
`browse` for everyone. If the submission is a **project**, optionally also set the
project `is_public`.

**Reject** (admin, with a note): status → `rejected`; the molecules stay `private`
to the contributor (nothing is deleted). The contributor sees the note and can fix +
resubmit.

Idempotence / dedup: a molecule whose inchikey is **already public** needs no
review — approval only promotes genuinely new/private inchikeys; a re-submission of
an already-public molecule is a no-op (merges the tag).

---

## 4. Integrity / access rules

- **Only an admin** moves a submission out of `pending`. A contributor can create /
  withdraw their own; they can't self-approve.
- **Public molecules are protected**: editing/deleting one requires admin (the
  existing molecule-delete gate already enforces admin-for-data; extend the same
  rule to "public" molecules generally). A contributor may freely delete their own
  `private` molecules.
- **No silent promotion**: `add_molecule` never yields a `public` molecule for a
  real user — the only path to `public` is approval (or the seed/import path).
- **Attribution is durable**: approved molecules keep `contributor` + `reviewed_by`,
  so the corpus records who added what and who cleared it.

---

## 5. API + UI

Contributor (login-gated):
```
POST   /submissions                 {kind, ref, proposed_tag, note}  -> pending
GET    /submissions                 -> mine
DELETE /submissions/{id}            -> withdraw (pending only)
GET    /dataset/molecules?scope=mine -> my public + private (staging view)
```

Admin:
```
GET    /admin/submissions                 -> the moderation queue (pending first)
POST   /admin/submissions/{id}/approve    {tag}   -> promote to public
POST   /admin/submissions/{id}/reject     {note}
```

UI:
- A **"Request to publish"** action on a project / a tag in the dataset browser →
  opens a small form (target tag + note) → creates the submission; a **"My
  contributions"** filter shows the contributor's private staging + submission
  status.
- An **admin-only Moderation panel** (gated on `is_admin`): the pending queue with
  each submission's molecules (thumbnails + counts), approve-with-tag / reject-with-
  note. Mirrors the existing admin affordances.

---

## 6. Sequencing

| Phase | Work |
|---|---|
| **1** | Molecule `visibility` + `contributor` (payload + store column, default public for existing); `add_molecule` stages logged-in users' molecules as `private`; `browse_molecules_page` visibility filter + `scope=mine`. |
| **2** | Submission model + store CRUD + contributor endpoints (request / list / withdraw) + "My contributions" view. |
| **3** | Admin moderation queue + approve (promote to public under a tag) / reject; extend the delete/edit gate to protect `public` molecules. |
| **4** | UI: "Request to publish" + the admin Moderation panel. |

Phase 1 is the load-bearing change (the public/private split); 2–4 build the review
loop and its surface.

---

## 7. Non-goals

- **Automated content/quality scanning** — a human admin reviews; no auto-accept.
- **Multi-tier reviewers / roles** — one admin role (as today); revisit if the
  contributor base grows.
- **Versioning the canonical corpus** — approval is append/merge; a full
  provenance-versioned dataset is a later concern.
- **Moderating private data** — a contributor's own private molecules are never
  reviewed or visible to others; only the promotion step is gated.

---

## 8. Relationship to the other gates

The three gates to public open access, now all specified:

1. **Read at scale** (scaling.md — done, validated at 58k) — everyone can browse the
   corpus without it having to fit in RAM.
2. **Compute under your own identity** (per-user-hpc.md — done, phases 1–5) — no one
   runs jobs under a shared account.
3. **Moderate what becomes shared** (this doc) — the corpus grows only by admin-
   approved contribution.

With all three, a stranger can arrive, browse the 58k, attach their own cluster,
featurize their molecules privately, and *request* to add them — and nothing they do
touches the shared dataset, the maintainer's compute, or the app until the admin
says so.
