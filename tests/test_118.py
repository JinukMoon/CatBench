"""1.1.8: in-memory input repairs and the optional CUDA-Dispersion D3 backend."""
import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, add_adsorbate, molecule

from catbench.adsorption.data.input_fixes import apply_input_fixes, reaction_adsorbate_indices


def _rxn(raw, ref, ads=None):
    return {"raw": raw, "ref_ads_eng": ref, "adsorbate_indices": ads or []}


def test_left_handed_cell_is_swapped_without_moving_atoms():
    slab = fcc111("Pt", (2, 3, 3), vacuum=8)
    cell = slab.cell.array.copy()
    slab.set_cell(cell[[1, 0, 2]], scale_atoms=False)      # same lattice, negative det
    assert np.linalg.det(slab.cell.array) < 0
    pos = slab.positions.copy()
    data = {"r1": _rxn({"star": {"atoms": slab, "stoi": -1, "energy_ref": 0.0}}, 0.0)}
    fixes = apply_input_fixes(data)
    out = data["r1"]["raw"]["star"]["atoms"]
    assert fixes == {"left_handed_cell": 1}
    assert np.linalg.det(out.cell.array) > 0
    assert np.allclose(out.positions, pos)


def test_zero_cell_family_gets_one_common_box():
    mol = molecule("C6H6")
    ads = mol.copy() + Atoms("O", positions=[[0, 0, 2.5]])
    for a in (mol, ads):
        a.set_cell(np.zeros((3, 3)))
        a.pbc = True
    gas = molecule("O2"); gas.set_cell(np.zeros((3, 3))); gas.pbc = True
    d0 = ads.positions - mol.positions[0]
    data = {"Fam_O* ": _rxn({"star": {"atoms": mol, "stoi": -1, "energy_ref": 0.0},
                             "Ostar": {"atoms": ads, "stoi": 1, "energy_ref": 0.0},
                             "O2gas": {"atoms": gas, "stoi": -0.5, "energy_ref": 0.0}}, 0.0)}
    fixes = apply_input_fixes(data)
    raw = data["Fam_O* "]["raw"]
    assert fixes == {"degenerate_cell": 3}
    for k in raw:
        assert np.linalg.matrix_rank(raw[k]["atoms"].cell.array) == 3
    # slab and adslab share translation and cell -> relative geometry identical
    assert np.allclose(raw["star"]["atoms"].cell.array, raw["Ostar"]["atoms"].cell.array)
    assert np.allclose(raw["Ostar"]["atoms"].positions - raw["star"]["atoms"].positions[0], d0)


def test_missing_star_uses_reactant_surface_when_energy_matches():
    c = fcc111("Pt", (2, 2, 3), vacuum=10)
    add_adsorbate(c, "C", 1.5, "fcc")
    ch = c.copy() + Atoms("H", positions=[c.positions[-1] + [0, 0, 1.1]])
    h2 = molecule("H2")
    raw = {"Cstar": {"atoms": c, "stoi": -1, "energy_ref": -100.0},
           "CHstar": {"atoms": ch, "stoi": 1, "energy_ref": -103.2},
           "H2gas": {"atoms": h2, "stoi": -0.5, "energy_ref": -6.8}}
    data = {"Pt_C* + 0.5H2 -> CH*": _rxn(raw, -103.2 + 100.0 + 3.4)}
    fixes = apply_input_fixes(data)
    r = data["Pt_C* + 0.5H2 -> CH*"]
    assert fixes == {"missing_star_relabel": 1}
    assert "star" in r["raw"] and "Cstar" not in r["raw"]
    assert r["adsorbate_indices"] == [len(ch) - 1]


def test_missing_star_left_alone_when_energy_does_not_match():
    c = fcc111("Pt", (2, 2, 3), vacuum=10)
    add_adsorbate(c, "C", 1.5, "fcc")
    ch = c.copy() + Atoms("H", positions=[c.positions[-1] + [0, 0, 1.1]])
    raw = {"Cstar": {"atoms": c, "stoi": -1, "energy_ref": -100.0},
           "CHstar": {"atoms": ch, "stoi": 1, "energy_ref": -103.2}}
    data = {"r": _rxn(raw, 999.0)}
    assert apply_input_fixes(data) is None
    assert "star" not in data["r"]["raw"]


def test_fragment_rule_ignores_spectator_water():
    c = fcc111("Pt", (3, 3, 3), vacuum=10)
    add_adsorbate(c, "C", 1.5, "fcc")
    w = molecule("H2O"); w.translate(c.positions[0] + [4, 4, 9])
    slab = c + w
    adslab = slab.copy() + Atoms("H", positions=[c.positions[-1] + [0, 0, 1.1]])
    idx = reaction_adsorbate_indices(slab, adslab)
    assert idx == [len(adslab) - 1]           # the C-H hydrogen, not a water H


def test_nothing_to_fix_returns_none():
    slab = fcc111("Pt", (2, 2, 3), vacuum=8)
    data = {"r": _rxn({"star": {"atoms": slab, "stoi": -1, "energy_ref": 0.0}}, 0.0)}
    assert apply_input_fixes(data) is None


def test_dispersion_backend_name_is_checked():
    pytest.importorskip("torch")
    from catbench.dispersion import DispersionCorrection
    with pytest.raises(ValueError):
        DispersionCorrection(backend="nope")


def test_cuda_dispersion_backend_without_package_says_how_to_install():
    try:
        import cuda_d3  # noqa: F401
        pytest.skip("CUDA-Dispersion is installed here")
    except ImportError:
        pass
    from catbench.dispersion.cuda_dispersion_backend import make_cuda_dispersion_d3
    with pytest.raises(ImportError, match="CUDA-Dispersion"):
        make_cuda_dispersion_d3("damp_bj", "pbe", 9000, 1600)


# ---- review 2026-12-01 (snu-astra) regressions
def test_rank2_slab_cell_is_left_alone():
    slab = fcc111("Pt", (2, 2, 3))            # cell z = 0, pbc [T, T, F]: a valid surface
    assert np.linalg.matrix_rank(slab.cell.array) == 2
    cell = slab.cell.array.copy()
    data = {"r": _rxn({"star": {"atoms": slab, "stoi": -1, "energy_ref": 0.0}}, 0.0)}
    assert apply_input_fixes(data) is None
    assert np.allclose(data["r"]["raw"]["star"]["atoms"].cell.array, cell)


def test_new_water_not_cancelled_against_spectator_water():
    s = fcc111("Pt", (3, 3, 3), vacuum=10)
    add_adsorbate(s, Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.97]]), 2.0, "ontop")
    spect = molecule("H2O"); spect.translate(s.positions[0] + [5, 5, 10])
    slab = s + spect                                           # OH* + spectator water
    o = len(s) - 2                                             # O of OH*
    new_h = slab.positions[o] + [0.95, 0, 0.2]
    adslab = slab.copy() + Atoms("H", positions=[new_h])       # H2O* + spectator water
    idx = reaction_adsorbate_indices(slab, adslab)
    spectator_h = {len(s) + 1, len(s) + 2}                     # H atoms of the solvent water
    new_water_h = {o + 1, len(adslab) - 1}                     # either H of the formed H2O
    assert len(idx) == 1 and idx[0] in new_water_h and idx[0] not in spectator_h


def test_left_handed_check_uses_swapped_pbc():
    a = Atoms("H2", positions=[[1, 1, 1], [7, 1, 1]], cell=np.diag([-10, 20, 30]), pbc=[True, False, False])
    data = {"r": _rxn({"star": {"atoms": a, "stoi": -1, "energy_ref": 0.0}}, 0.0)}
    assert apply_input_fixes(data) == {"left_handed_cell": 1}
    out = data["r"]["raw"]["star"]["atoms"]
    assert np.linalg.det(out.cell.array) > 0 and list(out.pbc) == [False, True, False]


def test_cuda_dispersion_rejects_extra_physics_options():
    from catbench.dispersion.cuda_dispersion_backend import make_cuda_dispersion_d3
    for kw in ({"s9": 0.0}, {"cn_func": "fourierd3"}):
        with pytest.raises(ValueError, match="unsupported"):
            make_cuda_dispersion_d3("damp_bj", "pbe", 9000, 1600, **kw)


# ---- second review (2026-12-01)
def test_spectator_across_periodic_image_still_cancels():
    s = fcc111("Pt", (3, 3, 3), vacuum=10)
    add_adsorbate(s, Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.97]]), 2.0, "ontop")
    spect = molecule("H2O"); spect.translate(s.positions[0] + [5, 5, 10])
    slab = s + spect
    o = len(s) - 2
    adslab = slab.copy() + Atoms("H", positions=[slab.positions[o] + [0.95, 0, 0.2]])
    # move only the spectator by one lattice vector in the adslab (same physical structure)
    for i in (len(s), len(s) + 1, len(s) + 2):
        adslab.positions[i] += adslab.cell[0]
    idx = reaction_adsorbate_indices(slab, adslab)
    assert idx[0] in {o + 1, len(adslab) - 1}


def _calc_obj(tmp_path, fixes):
    import os
    from ase.calculators.emt import EMT
    from catbench.adsorption import AdsorptionCalculation
    os.chdir(tmp_path)
    c = AdsorptionCalculation([EMT()], mlip_name="M", benchmark="X")
    c._input_meta = {"input_fixes": fixes} if fixes else {}
    return c


def test_legacy_result_without_settings_refused_when_repairs_apply(tmp_path):
    import json, os
    c = _calc_obj(tmp_path, {"left_handed_cell": 4})
    d = tmp_path / "res"; d.mkdir()
    (d / "M_result.json").write_text(json.dumps({"r1": {}}))
    with pytest.raises(RuntimeError, match="input repairs"):
        c._load_existing_results(str(d))


def test_legacy_structure_cache_dropped_when_repairs_apply(tmp_path):
    import json
    c = _calc_obj(tmp_path, {"degenerate_cell": 2})
    d = tmp_path / "res"; d.mkdir()
    sig6 = c._relax_sig()[:6]
    (d / "M_structure_cache.json").write_text(json.dumps({"__relax_config__": sig6, "k": {"e": 1}}))
    _, _, _, cache = c._load_existing_results(str(d))
    assert cache == {}
    c2 = _calc_obj(tmp_path, None)                        # no repairs: 1.1.7 cache kept
    _, _, _, cache2 = c2._load_existing_results(str(d))
    assert "k" in cache2


def test_spectator_across_periodic_image_rank2_cell():
    s = fcc111("Pt", (3, 3, 3))                    # rank-2 cell, pbc [T, T, F]
    add_adsorbate(s, Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.97]]), 2.0, "ontop")
    spect = molecule("H2O"); spect.translate(s.positions[0] + [3, 3, 9])
    slab = s + spect
    o = len(s) - 2
    adslab = slab.copy() + Atoms("H", positions=[slab.positions[o] + [0.95, 0, 0.2]])
    for i in (len(s), len(s) + 1, len(s) + 2):
        adslab.positions[i] += adslab.cell[0]
    idx = reaction_adsorbate_indices(slab, adslab)
    assert idx[0] in {o + 1, len(adslab) - 1}
