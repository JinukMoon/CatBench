"""In-memory repairs applied to loaded adsorption data before calculation (1.1.8).

Three defects in published CatHub structures stop some or all MLIPs although the
reactions themselves are well defined. They are repaired here, on the loaded
Atoms, so every source (catbench.org mirror, CatHub, an old raw file) gives the
same result and the raw files stay byte-identical to what was published:

1. Left-handed cell (negative determinant, e.g. YangIntrinsic2016 Rh18):
   swapping the first two lattice vectors makes it right-handed. The lattice is
   the same set of points and no Cartesian position moves. DeepMD-based models
   failed on such cells.
2. Cell of rank < 3 on a periodic structure (e.g. KoshyInvestigation2022's
   molecular "slabs" and gases with a zero cell): an orthorhombic box with
   ``vacuum`` Angstrom on every side is built. All surface structures of one
   family (reaction-name prefix before the first '_') share one translation and
   one box, so slab/adslab correspondence is kept exactly; each gas gets its own
   box. Applied only if every minimum-image distance in the new box equals the
   plain Cartesian distance.
3. No clean slab ('star') in a reaction between two covered surfaces (e.g.
   ``C* + 0.5H2 -> CH*`` in PatelGeneralizable2021, mgfieldslanders2018,
   HansenFirst2018): the reactant surface is used as the reference surface. This
   is done only if sum(stoi * energy_ref) reproduces the reaction's reference
   energy, i.e. the reference value is unchanged. The adsorbate is the set of
   atoms the product has and the reactant lacks, found by comparing H/C/N/O
   fragments (a z-based rule picks a solvent H on solvated slabs). Isomerisations
   (same atoms on both sides, e.g. HansenFirst2018 CH3CH* -> CH2CH2*) add no atom
   and are left unchanged (they stay skipped with stage 'input').

Each repair is counted and stamped into result.json (calculation_settings.input_fixes).
"""

from collections import Counter
from typing import Any, Dict, Optional

import numpy as np

ADS_ELEMENTS = {"H", "C", "N", "O"}
STAR_ENERGY_TOL = 1e-6


def _structures(rxn):
    return rxn.get("raw", {}) if isinstance(rxn, dict) else {}


# ---------------------------------------------------------------- 1. left-handed cell
def _fix_left_handed(atoms) -> bool:
    cell = np.asarray(atoms.cell.array, dtype=float)
    if np.linalg.matrix_rank(cell) < 3 or np.linalg.det(cell) >= 0:
        return False
    new = cell[[1, 0, 2]]
    if np.any(atoms.pbc):
        from ase.geometry import get_distances
        before = get_distances(atoms.positions, cell=cell, pbc=atoms.pbc)[1]
        after = get_distances(atoms.positions, cell=new, pbc=np.asarray(atoms.pbc)[[1, 0, 2]])[1]
        if np.abs(after - before).max() > 1e-9:
            return False
    pbc = list(atoms.pbc)
    atoms.set_cell(new, scale_atoms=False)
    atoms.pbc = [pbc[1], pbc[0], pbc[2]]
    return True


# ---------------------------------------------------------------- 2. degenerate cell
def _mic_equals_plain(pos, cell) -> float:
    from ase.geometry import get_distances
    _, dmic = get_distances(pos, cell=cell, pbc=True)
    dpl = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    return float(np.abs(dmic - dpl).max())


def _fix_degenerate_cells(data, vacuum: float) -> int:
    """Box periodic structures whose cell is entirely zero (surface ones by family, gases
    one by one). A rank-2 slab cell with pbc [T, T, F] is a valid surface and is left alone."""
    groups = {}   # group key -> list of Atoms
    for key, rxn in data.items():
        family = str(key).split("_", 1)[0]
        for name, spec in _structures(rxn).items():
            atoms = spec.get("atoms") if isinstance(spec, dict) else None
            # only a periodic structure with NO cell at all is broken (Koshy); a molecule
            # with pbc=False is a valid non-periodic system, and a rank-2 slab cell keeps
            # its real lattice
            if (atoms is None or not np.any(atoms.pbc)
                    or np.any(np.abs(np.asarray(atoms.cell.array)) > 0)):
                continue
            if "gas" in str(name) or not str(name).endswith("star"):
                gk = ("gas", key, name)
            else:
                gk = ("surface", family)
            groups.setdefault(gk, []).append(atoms)
    fixed = 0
    for members in groups.values():
        pos_all = np.vstack([a.positions for a in members])
        lo, hi = pos_all.min(0), pos_all.max(0)
        shift = vacuum - lo
        cell = np.diag(hi - lo + 2 * vacuum)
        if any(_mic_equals_plain(a.positions + shift, cell) > 1e-8 for a in members):
            continue
        for a in members:
            a.positions = a.positions + shift
            a.set_cell(cell, scale_atoms=False)
            a.pbc = True
            fixed += 1
    return fixed


# ---------------------------------------------------------------- 3. missing clean slab
def _fragments(atoms):
    """Connected H/C/N/O fragments (bonds to other elements ignored)."""
    from ase.neighborlist import NeighborList, natural_cutoffs
    idx = [i for i, a in enumerate(atoms) if a.symbol in ADS_ELEMENTS]
    nl = NeighborList(natural_cutoffs(atoms), self_interaction=False, bothways=True)
    nl.update(atoms)
    seen, frags = set(), []
    for i in idx:
        if i in seen:
            continue
        stack, frag = [i], []
        seen.add(i)
        while stack:
            j = stack.pop()
            frag.append(j)
            for k in nl.get_neighbors(j)[0]:
                if k not in seen and atoms[k].symbol in ADS_ELEMENTS:
                    seen.add(k)
                    stack.append(k)
        frags.append(sorted(frag))
    return frags


def _centroid(atoms, frag):
    from ase.geometry import find_mic
    pos = atoms.positions[frag]
    if np.any(atoms.pbc) and np.linalg.matrix_rank(atoms.cell.array) == 3:
        d, _ = find_mic(pos - pos[0], atoms.cell, atoms.pbc)
        pos = pos[0] + d
    return pos.mean(0)


def reaction_adsorbate_indices(slab, adslab):
    """Atoms the reaction adds to `slab`. Fragments of the same formula are paired
    nearest-centroid first, so an unchanged spectator (solvent water, surface H) cancels
    against itself and a newly formed molecule of the same formula is left over (e.g.
    OH* -> H2O* next to solvent water). Falls back to the height rule."""
    from catbench.utils.data_utils import detect_adsorbate_indices
    form = lambda a, f: "".join(sorted(a[i].symbol for i in f))
    sf = [(form(slab, f), _centroid(slab, f)) for f in _fragments(slab)]
    af = [(f, form(adslab, f), _centroid(adslab, f)) for f in _fragments(adslab)]
    def dist(c, c2):
        d = c - c2
        if np.any(adslab.pbc) and np.linalg.matrix_rank(adslab.cell.array) == 3:
            from ase.geometry import find_mic
            d = find_mic(d[None, :], adslab.cell, adslab.pbc)[0][0]
        return float(np.linalg.norm(d))

    pairs = sorted((dist(c, c2), i, j)
                   for i, (_, k, c) in enumerate(af)
                   for j, (k2, c2) in enumerate(sf) if k == k2)
    used_a, used_s = set(), set()
    for _, i, j in pairs:
        if i not in used_a and j not in used_s:
            used_a.add(i)
            used_s.add(j)
    changed = [f for i, (f, _, _) in enumerate(af) if i not in used_a]
    extra = Counter(adslab.get_chemical_symbols())
    extra.subtract(Counter(slab.get_chemical_symbols()))
    extra = +extra
    pool = [i for f in changed for i in f]
    have = Counter(adslab[i].symbol for i in pool)
    if not changed or any(have[e] < n for e, n in extra.items()):
        return detect_adsorbate_indices(slab, adslab)
    picked = []
    for el, n in extra.items():
        cand = [i for i in pool if adslab[i].symbol == el]
        if len(cand) > n:
            cand.sort(key=lambda i: -adslab[i].position[2])
        picked += cand[:n]
    return sorted(int(i) for i in picked)


def _fix_missing_star(key, rxn) -> bool:
    raw = _structures(rxn)
    if not raw or "star" in raw:
        return False
    react = [n for n, s in raw.items() if s.get("stoi", 0) < 0 and "gas" not in n and n.endswith("star")]
    prod = [n for n, s in raw.items() if s.get("stoi", 0) > 0 and n.endswith("star")]
    if len(react) != 1 or len(prod) != 1:
        return False
    try:
        calc = sum(s["stoi"] * s["energy_ref"] for s in raw.values())
        if abs(calc - rxn["ref_ads_eng"]) > STAR_ENERGY_TOL:
            return False
    except (KeyError, TypeError):
        return False
    slab, adslab = raw[react[0]].get("atoms"), raw[prod[0]].get("atoms")
    if slab is None or adslab is None:
        return False
    ads = reaction_adsorbate_indices(slab, adslab)
    if not ads:
        return False
    raw["star"] = raw.pop(react[0])
    rxn["adsorbate_indices"] = ads
    return True


# ---------------------------------------------------------------- entry point
def apply_input_fixes(data: Dict[str, Any], vacuum: float = 10.0) -> Optional[Dict[str, int]]:
    """Repair loaded adsorption data in place. Returns counts, or None if nothing changed."""
    left = 0
    for rxn in data.values():
        for spec in _structures(rxn).values():
            atoms = spec.get("atoms") if isinstance(spec, dict) else None
            if atoms is not None and _fix_left_handed(atoms):
                left += 1
    degenerate = _fix_degenerate_cells(data, vacuum)
    star = sum(_fix_missing_star(k, r) for k, r in data.items())
    out = {k: v for k, v in (("left_handed_cell", left), ("degenerate_cell", degenerate),
                             ("missing_star_relabel", star)) if v}
    return out or None
