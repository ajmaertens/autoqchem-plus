# Browsing and exporting descriptors

Everything on this page works without an account.

## Find molecules

The search box (**⌘K** / **Ctrl-K**) searches the whole corpus — not just what is on
screen — by molecular formula, SMILES, InChIKey, or dataset tag. Results paginate.

You can also filter the **Dataset** page by:

- **Tag** — a named collection, e.g. `Boronic_Acids`
- **Substructure** — a SMARTS pattern, e.g. `[OX2H]` for hydroxyls

## Make the dataset consistent before you export

This is the step most worth understanding.

Descriptors are only comparable across molecules when every molecule was computed **the
same way**. A tag is a label, not a guarantee: collections were often built up over years,
so one tag can contain calculations at several levels of theory.

The **Dataset consistency** panel tells you which situation you are in:

- **✓ complete** — every molecule shares one level of theory and one conformer protocol.
  Safe to compare and export.
- **⚠ mixed · N levels** — the selection spans N methods. Comparing descriptors across
  them is not meaningful.

When a dataset is mixed, the panel lists each level-of-theory + conformer-protocol
combination with the number of molecules that have it (a molecule computed two ways
counts under both). **Click one** to narrow the dataset to exactly those molecules —
"(not recorded)" narrows to runs whose method was never recorded. The badge
flips to *complete*, and the browser, the common core and the export all follow.

> Mixed datasets usually have one dominant method. `Boronic_Acids`, for example, is 1,669
> molecules across 9 combinations — but 1,604 of them (96%) share a single level of theory.
> Narrowing keeps almost everything and makes the set sound.

## The common core

For a dataset of related molecules, **Find common core** locates the maximum common
substructure and reports, for each core position, the element and the mean ± standard
deviation of its atomic descriptors across the dataset.

This aligns per-atom descriptors across different molecules: `core3` means the same
scaffold position in every molecule, so those columns are directly comparable.

Narrow to one method first — core statistics computed across different levels of theory
are not comparable.

## Export

**Export molecular descriptor table** produces a CSV:

- `molecule` — InChIKey
- `smiles` — canonical SMILES
- `level_of_theory`, `conformer_source` — the method that row's numbers came from
- one column per descriptor

Each row comes from **one** method. If a molecule was computed more than once at
different levels of theory, those runs are never averaged together: with a method
selected, the row uses that method; without one, it uses the molecule's newest successful
run, and the `level_of_theory` column says which.

Options:

- **Descriptor preset** — `min_max` (global + atomic min/max), `global`, or `all`
- **Conformer aggregation** — **Boltzmann average** (population-weighted at 298.15 K) or
  **lowest-energy conformer**
- **Include common-core descriptors** — adds `core<n>_<element>_<descriptor>` columns

The export covers the current selection, including any search, substructure or method
filter. One export is limited to 5,000 molecules; narrow the selection if you hit that.

## Export the structures

**Download structures** gives the same selection's 3D geometries as a zip:

- `structures/<InChIKey>.xyz` — one multi-frame XYZ per molecule (Å). Choose **all
  conformers** or the **lowest-energy conformer only**. Each frame's comment line reads
  `<InChIKey> <calc id> conf=<i> E=<energy> Eh | <level of theory>`.
- `manifest.csv` — every molecule in the selection, the run its structures came from, and
  why a molecule has no file (`failed`, `no result`, `no geometry`).
- `README.txt` — the version, the date and the selection.

Each molecule's structures come from the same run as its row in the descriptor CSV, so
the two exports line up.

## Export the engine outputs

Runs from version 1.2.0 on keep their raw files. For every conformer that means the
engine's log / output, its input file and the final geometry; binary checkpoints and
wavefunction files are not kept. Cluster usernames, hostnames and scratch paths are
replaced with `<user>`, `<cluster>` and `<scratch>`.

- **Outputs** on a molecule's page downloads that run's `.tar.gz`.
- **Download outputs** on the Dataset page downloads the whole selection:
  `outputs/<InChIKey>/<calc id>.tar.gz` per molecule, the same run as its CSV row and XYZ
  file, plus a `manifest.csv` saying which molecules have none (a run from before 1.2.0,
  or no completed run). The page shows how many molecules have outputs, and the download
  size, before you start. One download is limited to 2 GB. Molecules from the legacy corpus carry the one geometry that was
stored for them.
