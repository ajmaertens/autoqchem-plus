---
title: Auto-QChem+
emoji: ⚛️
colorFrom: indigo
colorTo: purple
short_description: Automated molecular featurization with DFT, xTB and MLIPs
thumbnail: https://huggingface.co/spaces/amaertens/autoqchem-plus/resolve/main/src/autoqchem_plus/api/static/autoqchem-social.png
sdk: docker
app_port: 7860
pinned: false
license: gpl-3.0
---

# Auto-QChem+ — open demo

Modernized DFT/MLIP descriptor & property-prediction platform. This Space runs
the **self-contained offline demo** (no cluster): add a molecule, view its 2D +
Mol* 3D structure, extract descriptors, browse/export the dataset, run feature
analytics, and predict a property with uncertainty — on bundled sample data.

To deploy: create a **Docker** Space, add this repo's `Dockerfile` (copy the repo
in), and this README's front-matter. The full app (real Hoffman2/MLIP compute)
runs from source with `uvicorn autoqchem_plus.api.demo:app`.
