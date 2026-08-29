# The REST API

Everything the web app does is a public REST call. Interactive schema at
**[/docs](https://amaertens-autoqchem-plus.hf.space/docs)** on any deployment.

Reads are open. Writes may require an API key, and running calculations always requires an
account with a connected cluster.

## Browsing

```bash
BASE=https://amaertens-autoqchem-plus.hf.space

# search the corpus (formula / SMILES / InChIKey / tag)
curl "$BASE/dataset/molecules?q=C22H&limit=10"

# one dataset, and the methods it spans
curl "$BASE/dataset/molecules?tag=Boronic_Acids&limit=10"
curl "$BASE/dataset/methods?tag=Boronic_Acids"
```

`/dataset/methods` returns each level-of-theory + conformer-protocol combination with a
count, plus `"complete": true|false`.

## Narrowing to one method

Pass `level_of_theory` and `conformer_source` to any dataset endpoint to restrict the
selection — and the descriptors it reports — to a single method:

```bash
curl -G "$BASE/dataset/methods" \
  --data-urlencode "tag=Boronic_Acids" \
  --data-urlencode "level_of_theory=APFD/6-31G*" \
  --data-urlencode "conformer_source=openbabel"
```

## Exporting

```bash
curl -G "$BASE/export/descriptors.csv" \
  --data-urlencode "tag=Boronic_Acids" \
  --data-urlencode "level_of_theory=APFD/6-31G*" \
  --data-urlencode "aggregation=boltzmann" \
  --data-urlencode "include_core=true" \
  -o descriptors.csv
```

| parameter | values |
|---|---|
| `preset` | `min_max` (default), `global`, `all` |
| `aggregation` | `boltzmann`, `lowest` |
| `include_core` | `true` to add `core<n>_<element>_<descriptor>` columns |
| `tag`, `q`, `substructure`, `level_of_theory`, `conformer_source` | narrow the selection |

One export is capped at 5,000 molecules.

## A single molecule

```bash
curl "$BASE/calculations/<calc_id>/descriptors"      # global + atomic descriptors
curl "$BASE/calculations/<calc_id>/conformers"       # geometries, energies, populations
curl "$BASE/calculations/<calc_id>/conformers.xyz"   # multi-frame XYZ
curl "$BASE/calculations/<calc_id>/manifest.json"    # provenance: method, versions, inputs
```

## Health and capabilities

```bash
curl "$BASE/health"
```

Reports the version, available engines, whether a shared executor is configured
(`null` means bring-your-own-cluster), enabled optional features, and the export cap.

## Notes

- Feature **analysis** and **property prediction** exist in the codebase but are not
  enabled on the public deployment while their scientific details are reviewed. Their
  endpoints return 404 there and are absent from `/docs`.
- Requests are bounded so one caller cannot monopolise the service: `/calculations` pages
  at 500, exports at 5,000 molecules, and SMILES inputs at 600 characters.
