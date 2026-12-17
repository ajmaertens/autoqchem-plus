# What's new

Auto-QChem+ uses [semantic versioning](https://semver.org): the version in the sidebar
is the release you are using, followed by the exact build (commit) it was deployed from.

## 1.2.1 — 2026-12-17

**New**

- **A refreshed look:** Public Sans headings, a new hexagon logo, sentence-case labels,
  and link previews that show the app. The layout now fits phone screens.

**Fixes**

- **A wrong scratch folder now says so.** A connection whose scratch folder the cluster
  does not have (for example Hoffman2 set up through the generic Slurm preset, which gave
  `/scratch/<user>/aqp`) used to pass **Test** and then fail every run with an upload
  error. **Test** now checks the scratch folder, runs fail as **Cluster setup problem**
  naming the folder, and a campaign stops after the first such failure instead of
  failing each molecule in turn.
- **The scratch folder can be changed** on an existing connection, under **Scratch
  folder, engines & account**. Hoffman2 connections saved with `/scratch/…` or `/tmp`
  are moved to `/u/scratch/…` on the next start, and a Hoffman2 host entered through a
  generic preset gets the Hoffman2 settings.
- A failed **Test** now shows its reason on the Compute page.
- `.webp` images are served with the right content type.

## 1.2.0 — 2026-12-14

**New**

- **Download structures** on the Dataset page: the selection's 3D geometries as a zip of
  multi-frame XYZ files (all conformers or the lowest-energy one), with a manifest, from
  the same run per molecule as the descriptor CSV.
- **Engine outputs are kept.** Every run from this version on archives its engine
  logs/outputs, input files and final geometries (not binary checkpoints), with cluster
  usernames, hosts and scratch paths scrubbed. Download one run's from the molecule page
  (**Outputs**), or a whole selection's from the Dataset page (**Download outputs**).
  Public runs' outputs are open to everyone, like their descriptors. Runs from before
  1.2.0 have none.

**Clusters**

- **Hoffman2 moved to Slurm.** OARC replaced Grid Engine with Slurm on a new login host,
  `hoffman2.oarc.ucla.edu`. The Hoffman2 preset now uses it, and saved Hoffman2
  connections move over on their own (same key and scratch). A *legacy* Grid Engine
  preset remains for groups with an exception from OARC.
- **Engines your cluster doesn't provide.** Under Compute → *Engines & account*, point a
  connection at an engine you installed yourself (on Hoffman2, xtb and CREST). Set the
  Slurm account there too. **Test** now checks each engine the way a job will see it.
- Multi-core jobs on Slurm clusters get the cores they ask for: threads for Gaussian
  and CREST, MPI ranks for ORCA. Before, they got one core, and ORCA could not start.

**Fixes that change results**

- **ORCA energies.** After the TD-DFT step, ORCA reports the excited state's energy as
  its final energy, and the app stored that, several eV too high. ORCA runs from before
  1.2.0 carry that energy.
- **CREST as the conformer source now runs CREST.** Before, it optimized one RDKit
  conformer under a CREST label.
- **xtb runs get xtb descriptors**: HOMO, LUMO, gap, dipole and atomic charges, not only
  the energy.
- A DFT run that produced no energy is now marked failed instead of done.

## 1.1.0 — 2026-09-25

From a round of user testing.

**Privacy and accounts**

- The job queue shows only your own jobs and campaigns. Finished results on public
  molecules are still everyone's, on the Dataset page, without who ran them.
- Molecules in a private project stay private (including when you run the project as a
  campaign) until you publish them through Moderation. A restart no longer makes staged
  molecules public.
- Only a project's owner or collaborators can run it or add to it.
- New accounts accept an acceptable-use & data-sharing agreement; existing accounts are
  asked once.

**Running calculations**

- Batch campaigns and project runs can choose the method, the same as a single molecule:
  functional, geometry (optimize, or a single point on the conformer geometry), separate
  optimization and property basis sets, and solvation.
- *Gas phase* is really gas phase. It used to fall back to the engine default,
  SMD(dichloromethane).
- The form shows the level of theory a run will be recorded as.
- Step-by-step SSH key setup on the Compute page, with the commands ready to copy.

**Results and datasets**

- Runs at different levels of theory on the same molecule are kept apart: the molecule
  page shows the run you pick, and exports never average across methods. Each export
  row says which level of theory it came from.
- The dataset-consistency panel counts molecules, and each option opens exactly that
  many.
- Failed runs are yours to delete. They never count as results: the export marks them in
  a `status` column.

**Interface**

- A loading indicator on searches, **Reset filters**, and dataset links that open on
  their dataset.
- Going back to the Dataset returns to where you were.
- The 3D viewer releases its graphics context when you leave a molecule, and explains
  itself if 3D can't start; its toolbar is gone.
- Cleaner 2D atom maps (no stacked hydrogens), long names that truncate, and a way back
  from the documentation.
- The running version is shown in the sidebar, with this page.

## 1.0.0 — 2026-07-08

Production launch: the public app on a Hugging Face Space, backed by managed Postgres and
serving the ~52,000-molecule legacy corpus, with per-user cluster compute, projects,
moderation, the dataset browser, descriptor export and the molecule viewer.
