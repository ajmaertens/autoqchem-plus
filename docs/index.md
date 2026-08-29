# Auto-QChem+

**Automated quantum-chemical featurization of molecules.** Give it a structure; get back a
few hundred electronic, thermochemical, NMR, charge and steric descriptors, ready for
data-driven chemistry.

There are two ways to use it, and you only need an account for the second.

### 1. Use the published feature libraries

A public corpus of ~52,000 molecules with computed descriptors is browsable at
**[amaertens-autoqchem-plus.hf.space](https://amaertens-autoqchem-plus.hf.space)** — no
account, no setup. Search it, narrow it to a set that is internally consistent, and export
a descriptor table as CSV.

→ **[Browsing and exporting descriptors](browsing.md)**

### 2. Run your own calculations

Auto-QChem+ does not own a compute cluster. You connect **your** HPC account, and jobs run
there under your identity. Submit one molecule or a CSV batch, watch the queue, and the
descriptors land in your dataset.

→ **[Running your own calculations](running-calculations.md)**

---

## What it computes

| | |
|---|---|
| **DFT** | Gaussian 16 and ORCA, run as a chained `opt → freq → SP → TD-DFT → NMR` job for the fullest descriptor set |
| **Semiempirical** | xTB (GFN2) — fast, useful for large screens |
| **MLIP** | Machine-learned interatomic potentials (UMA, eSEN, MACE) where configured |
| **Conformers** | RDKit ETKDG or CREST, Boltzmann-averaged or lowest-energy |

The descriptor list is documented in **[descriptor coverage](descriptor_coverage.md)**.

## Other pages

- **[The REST API](api.md)** — everything the web app does, scriptable
- **[Descriptor coverage](descriptor_coverage.md)** — what is extracted, and from where
- **[Source on GitHub](https://github.com/ajmaertens/autoqchem-plus)**

## Credit

Auto-QChem+ is a modernization of [Auto-QChem](https://github.com/doyle-lab-ucla/auto-qchem)
from the Doyle lab at UCLA. If you use it, please cite the original paper:

> A. M. Żurański *et al.*, *Auto-QChem: an automated workflow for the generation and storage
> of DFT calculations for organic molecules.* React. Chem. Eng. **2022**, 7, 1276.
> [10.1039/D2RE00030J](https://doi.org/10.1039/D2RE00030J)
