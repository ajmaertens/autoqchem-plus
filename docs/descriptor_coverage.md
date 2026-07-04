# Descriptor coverage audit

Every descriptor from the two references — the original
[auto-qchem](https://github.com/doyle-lab-ucla/auto-qchem) `gaussian_log_extractor`
and the SigmanGroup [Get_Properties](https://github.com/SigmanGroup/Get_Properties)
notebook — checked against Auto-QChem+, with the engine(s) that supply it.

**Extraction paths:** `cclib` (Gaussian/generic), `gaussian_log.py` (regex for what
cclib drops from chained logs), `orca_log.py` (ORCA 6, which cclib can't parse),
`morféus` (geometric, from any engine's geometry).

Legend: ✅ captured · 🟡 partial / on-demand · ⬜ not yet

## Global / molecular

| Reference descriptor | Auto-QChem+ | Engine(s) | Notes |
|---|---|---|---|
| `E_scf` | ✅ `scf_energy` | Gaussian, ORCA, cclib | eV |
| `E_zpe` / zero-point | ✅ `zero_point_energy` | Gaussian, ORCA | Hartree |
| `H` (enthalpy) | ✅ `enthalpy` | Gaussian, ORCA | Hartree |
| `G` (Gibbs) | ✅ `free_energy` | Gaussian, ORCA | Hartree |
| entropy (GoodVibes `S`) | ✅ `entropy` | Gaussian | Hartree/K (Gaussian); ORCA prints T·S |
| `E_/H_/G_thermal_correction` | 🟡 | Gaussian | totals captured; per-correction terms not split out |
| `homo_energy`, `lumo_energy` | ✅ | Gaussian, ORCA, cclib | eV |
| `electronegativity`, `hardness` | ✅ | Gaussian, ORCA | derived |
| `dipole` | ✅ `dipole` | Gaussian, ORCA, cclib | Debye |
| polarizability | ✅ `polarizability` | Gaussian (cclib) | isotropic, a.u. |
| `molar_mass` | ✅ `molar_mass` | Gaussian (`gaussian_log`) | amu |
| `electronic_spatial_extent` | ✅ `electronic_spatial_extent` | Gaussian (`gaussian_log`) | ⟨R²⟩ au |
| `stoichiometry` | ✅ (molecule.formula) | RDKit | stored on the molecule, not as a numeric descriptor |
| `number_of_atoms`, `charge`, `multiplicity`, `converged` | ✅ | cclib | on `ExtractionResult`, metadata |
| `molar_volume` | 🟡 | — | approximated by `sasa_volume`; Gaussian `volume` keyword not yet requested |
| vibrational summary | ✅ `n_imaginary_freq`, `lowest/highest_frequency` | Gaussian (cclib) | cm⁻¹ |
| TD-DFT first transition | ✅ `first_excitation_energy`, `first_oscillator_strength` | Gaussian, ORCA | eV |
| `ES_root_dipole` / `_molar_volume` / `_spatial_extent` | ⬜ | Gaussian | excited-state (relaxed density) properties — pending |

## Atomic (per-atom)

| Reference descriptor | Auto-QChem+ | Engine(s) | Notes |
|---|---|---|---|
| `Mulliken_charge` | ✅ `mulliken_charge` | Gaussian, ORCA, cclib | |
| Löwdin charge | ✅ `lowdin_charge` | ORCA, cclib | |
| `APT_charge` | ✅ `apt_charge` | Gaussian (`gaussian_log`) | |
| `NPA_charge` (NBO) | ✅ `npa_charge` | Gaussian, cclib | |
| `NPA_core/valence/Rydberg/total` | ✅ `npa_core/valence/rydberg/total` | Gaussian (`gaussian_log`) | NBO decomposition |
| Hirshfeld charge | ✅ `hirshfeld_charge` | Gaussian, ORCA | |
| CM5 charge | ✅ `cm5_charge` | Gaussian (cclib) | |
| CHelpG / ESP charge | ✅ `chelpg_charge` | Gaussian, ORCA | |
| `NMR_shift` | ✅ `nmr_shielding` | Gaussian | isotropic shielding (shift = ref − shielding) |
| `NMR_anisotropy` | ✅ `nmr_anisotropy` | Gaussian (`gaussian_log`) | |
| NMR coupling constants (Get_Properties) | ⬜ | Gaussian | cclib exposes `nmrcouplingtensors`; not surfaced yet |
| `VBur` / %V_bur | ✅ `percent_buried_volume` | any (morféus) | + on-demand radial scan |
| `X`, `Y`, `Z` | ✅ (conformer geometry) | any | stored per conformer, not as descriptors |
| `ES_root_*` atomic (TD-DFT) | ⬜ | Gaussian | excited-state charges — pending |

## Geometric / steric (Get_Properties)

| Reference | Auto-QChem+ | Notes |
|---|---|---|
| Sterimol L / B1 / B5 | 🟡 `sterimol` | on-demand (needs a substituent axis) |
| buried Sterimol | ⬜ | morféus supports it; not wired |
| buried volume + scan | ✅ `buried_volume` scan | on-demand |
| pyramidalization | ✅ `pyramidalization_P`, `_angle` | auto at 3-coord centres |
| SASA area / volume / sphericity | ✅ `sasa_area/volume/sphericity` | auto |
| bond distance / angle / dihedral | ✅ | on-demand `measure` |
| plane angle | ✅ `plane_angle` | on-demand `measure` (6 atoms → two planes) |
| IR stretch frequency / intensity | 🟡 | global summary captured; targeted per-stretch pending |

## Remaining gaps (tracked)

- **NMR J-couplings** — surface `nmrcouplingtensors` as pairwise descriptors.
- **TD-DFT `ES_root_*`** — excited-state relaxed-density dipole / spatial extent / charges.
- **buried Sterimol** and **targeted IR stretch** — on-demand geometric/vibrational.
- **`molar_volume`** — request Gaussian `volume`, or standardize on `sasa_volume`.
- **ORCA NMR** — the shielding block isn't in the parsed layout yet (Gaussian NMR is covered).

Every **core** auto-qchem descriptor and the bulk of Get_Properties is captured by
at least one engine; the items above are enhancements rather than core coverage.
