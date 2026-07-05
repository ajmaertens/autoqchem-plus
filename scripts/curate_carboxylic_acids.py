"""Curate a diverse set of 100 carboxylic acids for the standing dataset.

Every entry must contain a carboxylic-acid group (SMARTS C(=O)[OH]); we validate
with RDKit, canonicalize, dedupe by InChIKey, and tag by family. Writes a plain
SMILES+tag list that the dataset-build campaign consumes.
"""
from __future__ import annotations

import json

from rdkit import Chem

# (SMILES, family tag) -- curated for breadth: chain length, branching, rings,
# aromatics + substituent electronics, unsaturation, di-acids, halogens,
# hydroxy/keto, hetero-aromatics, and common bioactive acids.
CANDIDATES = [
    # straight-chain aliphatic
    ("OC=O", "aliphatic"), ("CC(=O)O", "aliphatic"), ("CCC(=O)O", "aliphatic"),
    ("CCCC(=O)O", "aliphatic"), ("CCCCC(=O)O", "aliphatic"), ("CCCCCC(=O)O", "aliphatic"),
    ("CCCCCCC(=O)O", "aliphatic"), ("CCCCCCCC(=O)O", "aliphatic"),
    ("CCCCCCCCC(=O)O", "aliphatic"), ("CCCCCCCCCC(=O)O", "aliphatic"),
    # branched
    ("CC(C)C(=O)O", "branched"), ("CC(C)(C)C(=O)O", "branched"),
    ("CCC(C)C(=O)O", "branched"), ("CC(C)CC(=O)O", "branched"),
    ("CCCCC(CC)C(=O)O", "branched"), ("CC(C)(C)CC(=O)O", "branched"),
    # cyclic aliphatic
    ("OC(=O)C1CC1", "cyclic"), ("OC(=O)C1CCC1", "cyclic"), ("OC(=O)C1CCCC1", "cyclic"),
    ("OC(=O)C1CCCCC1", "cyclic"), ("OC(=O)C1CCCCCC1", "cyclic"),
    ("OC(=O)C1CCC(C)CC1", "cyclic"), ("OC(=O)C1CCCCC1C", "cyclic"),
    # alpha/beta functionalized aliphatic
    ("OCC(=O)O", "hydroxy"), ("CC(O)C(=O)O", "hydroxy"), ("OCC(O)C(=O)O", "hydroxy"),
    ("CC(=O)C(=O)O", "keto"), ("CCC(=O)CC(=O)O", "keto"), ("CC(=O)CCC(=O)O", "keto"),
    ("OC(=O)CO", "hydroxy"), ("NCC(=O)O", "amino"), ("CC(N)C(=O)O", "amino"),
    ("CSCCC(=O)O", "thioether"), ("COCC(=O)O", "ether"), ("COCCOCC(=O)O", "ether"),
    # halogenated
    ("OC(=O)CCl", "halogen"), ("OC(=O)C(Cl)Cl", "halogen"), ("OC(=O)C(Cl)(Cl)Cl", "halogen"),
    ("OC(=O)CBr", "halogen"), ("OC(=O)CF", "halogen"), ("OC(=O)C(F)(F)F", "halogen"),
    ("OC(=O)CCCl", "halogen"), ("OC(=O)C(C)Br", "halogen"),
    # unsaturated
    ("C=CC(=O)O", "unsaturated"), ("CC(=C)C(=O)O", "unsaturated"), ("C/C=C/C(=O)O", "unsaturated"),
    ("OC(=O)/C=C/C=C/C", "unsaturated"), ("C#CC(=O)O", "unsaturated"),
    ("OC(=O)CC=C", "unsaturated"), ("OC(=O)/C=C/c1ccccc1", "unsaturated"),
    # di-acids
    ("OC(=O)C(=O)O", "diacid"), ("OC(=O)CC(=O)O", "diacid"), ("OC(=O)CCC(=O)O", "diacid"),
    ("OC(=O)CCCC(=O)O", "diacid"), ("OC(=O)CCCCC(=O)O", "diacid"),
    ("OC(=O)/C=C\\C(=O)O", "diacid"), ("OC(=O)/C=C/C(=O)O", "diacid"),
    ("OC(=O)c1ccccc1C(=O)O", "diacid"),
    # benzoic acid + substituents (electronics)
    ("OC(=O)c1ccccc1", "aromatic"), ("Cc1ccccc1C(=O)O", "aromatic"),
    ("Cc1cccc(C(=O)O)c1", "aromatic"), ("Cc1ccc(C(=O)O)cc1", "aromatic"),
    ("COc1ccc(C(=O)O)cc1", "aromatic"), ("COc1cccc(C(=O)O)c1", "aromatic"),
    ("OC(=O)c1ccc(O)cc1", "aromatic"), ("OC(=O)c1cccc(O)c1", "aromatic"),
    ("Oc1ccccc1C(=O)O", "aromatic"), ("Nc1ccc(C(=O)O)cc1", "aromatic"),
    ("OC(=O)c1ccc(N)cc1", "aromatic"), ("OC(=O)c1ccc([N+](=O)[O-])cc1", "aromatic"),
    ("OC(=O)c1cccc([N+](=O)[O-])c1", "aromatic"), ("OC(=O)c1ccc(Cl)cc1", "aromatic"),
    ("OC(=O)c1ccc(Br)cc1", "aromatic"), ("OC(=O)c1ccc(F)cc1", "aromatic"),
    ("OC(=O)c1ccc(C(F)(F)F)cc1", "aromatic"), ("OC(=O)c1ccc(C#N)cc1", "aromatic"),
    ("OC(=O)c1ccc(C(C)(C)C)cc1", "aromatic"), ("OC(=O)c1ccccc1Cl", "aromatic"),
    ("OC(=O)c1cc(Cl)cc(Cl)c1", "aromatic"), ("OC(=O)c1ccc(C=O)cc1", "aromatic"),
    ("OC(=O)c1ccc(cc1)c1ccccc1", "aromatic"), ("OC(=O)c1cccc2ccccc12", "aromatic"),
    ("OC(=O)c1ccc2ccccc2c1", "aromatic"),
    # aryl-alkyl acids
    ("OC(=O)Cc1ccccc1", "arylalkyl"), ("OC(=O)CCc1ccccc1", "arylalkyl"),
    ("OC(=O)C(C)c1ccccc1", "arylalkyl"), ("OC(=O)C(O)c1ccccc1", "arylalkyl"),
    ("OC(=O)Cc1ccc(O)cc1", "arylalkyl"), ("OC(=O)Cc1ccc(Cl)cc1", "arylalkyl"),
    ("OC(=O)C(C)c1ccc(CC(C)C)cc1", "arylalkyl"),
    # hetero-aromatic
    ("OC(=O)c1ccncc1", "heteroaromatic"), ("OC(=O)c1cccnc1", "heteroaromatic"),
    ("OC(=O)c1ncccc1", "heteroaromatic"), ("OC(=O)c1ccco1", "heteroaromatic"),
    ("OC(=O)c1cccs1", "heteroaromatic"), ("OC(=O)c1cc[nH]c1", "heteroaromatic"),
    ("OC(=O)c1ccc[nH]1", "heteroaromatic"), ("OC(=O)c1cn[nH]c1", "heteroaromatic"),
    ("OC(=O)c1ccc2ccccc2n1", "heteroaromatic"), ("OC(=O)c1ccc2[nH]ccc2c1", "heteroaromatic"),
    ("OC(=O)c1csc(n1)C", "heteroaromatic"),
    # bioactive / natural
    ("OC(=O)c1ccccc1O", "bioactive"), ("CC(=O)Oc1ccccc1C(=O)O", "bioactive"),
    ("OC(=O)C(O)c1ccccc1", "bioactive"), ("OC(=O)CCc1ccc(O)cc1", "bioactive"),
    ("OC(=O)/C=C/c1ccc(O)cc1", "bioactive"), ("OC(=O)Cc1c[nH]c2ccccc12", "bioactive"),
    ("OC(=O)C1CCCN1", "bioactive"), ("OC(=O)[C@@H]1CCCN1", "bioactive"),
    ("OC(=O)CC(O)(CC(=O)O)C(=O)O", "bioactive"), ("OC(=O)C(O)C(O)C(=O)O", "bioactive"),
]


def main():
    seen, out = set(), []
    cooh = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
    for smi, tag in CANDIDATES:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            print(f"  ! invalid SMILES skipped: {smi}")
            continue
        if not mol.HasSubstructMatch(cooh):
            print(f"  ! no COOH, skipped: {smi}")
            continue
        ik = Chem.MolToInchiKey(mol)
        if ik in seen:
            continue
        seen.add(ik)
        out.append({"canonical_smiles": Chem.MolToSmiles(mol),
                    "tags": ["carboxylic_acids", tag]})
    # trim to exactly 100, dropping extras from the largest family first (keeps breadth)
    from collections import Counter
    while len(out) > 100:
        biggest = Counter(m["tags"][1] for m in out).most_common(1)[0][0]
        for i in range(len(out) - 1, -1, -1):
            if out[i]["tags"][1] == biggest:
                out.pop(i); break
    print(f"{len(out)} unique valid carboxylic acids")
    json.dump({"molecules": out}, open("scripts/carboxylic_acids_100.json", "w"), indent=1)
    print("families:", dict(Counter(m["tags"][1] for m in out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
