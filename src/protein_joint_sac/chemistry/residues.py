"""E016 residue descriptors in the original online feature order."""

import numpy as np

from ..contracts import AA

INDEX = {a: i for i, a in enumerate(AA)}
# Side-chain heavy elements and chi counts, in canonical AA order.
_ELEMENTS = (
    "C",
    "CS",
    "CCOO",
    "CCCOO",
    "CCCCCCC",
    "",
    "CCCCNN",
    "CCCC",
    "CCCCN",
    "CCCC",
    "CCSC",
    "CCON",
    "CCC",
    "CCCON",
    "CCCCNNN",
    "CO",
    "CCO",
    "CCC",
    "CCCCCCCCCN",
    "CCCCCCCO",
)
_CHI = (0, 1, 2, 3, 2, 0, 2, 2, 4, 2, 3, 2, 2, 3, 4, 1, 1, 1, 2, 2)
_GROUPS = dict(
    carboxyl="DE",
    primary_amine="K",
    guanidino="R",
    amide="NQ",
    imidazole="H",
    hydroxyl="STY",
    indole="W",
    thiol="C",
    thioether="M",
    gly="G",
    pro="P",
    cys="C",
    beta_branched="ITV",
    aromatic="FWHY",
)
CHEM_NAMES = (
    *(f"sidechain_{e}" for e in "CNOS"),
    "sidechain_heavy_total",
    *_GROUPS,
    "chi_count",
    "cyclic_constraint",
    "carbon_only_sidechain",
)


def chemistry_table():
    return np.array(
        [
            [
                *(atoms.count(e) for e in "CNOS"),
                len(atoms),
                *(aa in group for group in _GROUPS.values()),
                chi,
                aa == "P",
                set(atoms) == {"C"},
            ]
            for aa, atoms, chi in zip(AA, _ELEMENTS, _CHI, strict=True)
        ],
        dtype=np.float64,
    )
