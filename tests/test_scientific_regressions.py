"""Regression tests for scientific, topology, and MDP audit fixes (v0.2.2)."""

import numpy as np

from gromacs_input_generator import (
    gmx_check,
    md_cell,
    mdff,
    mdp,
    system_model,
    topology,
    writer,
)


def test_thermostat_groups_do_not_overlap_on_ions():
    """Water_and_ions and non-Water_and_ions must be disjoint when ions are present."""
    model = system_model.build_system(
        ["C", "O", "H", "H", "Na"],
        [(0, 0, 0), (5, 0, 0), (5.96, 0, 0), (4.76, 0.93, 0), (10, 0, 0)],
        [(1, 2), (1, 3)],
        formal_charges=[0, 0, 0, 0, 1],
        infer_bonds=False,
    )
    topo = topology.build_topology(model, None, "TIP3P")
    groups = writer.index_groups(topo)
    assert set(groups["Water_and_ions"]).isdisjoint(set(groups["non-Water_and_ions"]))
    s = mdp.default_mdp_settings()
    s["tc_grps_split"] = True
    text = mdp.stage_mdp("nvt", s, {k: True for k in groups})
    assert "Water_and_ions non-Water_and_ions" in text


def test_em_cg_and_lbfgs_emit_dflexible():
    s = mdp.default_mdp_settings()
    for integ in ("cg", "l-bfgs"):
        s["em_integrator"] = integ
        text = mdp.stage_mdp("em", s)
        assert "-DFLEXIBLE" in text


def test_mdff_settles_with_non_zero_oxygen_falls_back_to_constraints():
    """GROMACS SETTLE requires OW at index 1; H-O-H order must emit constraints."""
    mt = topology.MolType(
        name="HOH",
        source="mdff",
        atoms=[
            {"name": "H1", "type": "HW", "charge": 0.417, "mass": 1.008, "resnr": 1, "resname": "HOH", "element": "H"},
            {"name": "O", "type": "OW", "charge": -0.834, "mass": 15.999, "resnr": 1, "resname": "HOH", "element": "O"},
            {"name": "H2", "type": "HW", "charge": 0.417, "mass": 1.008, "resnr": 1, "resname": "HOH", "element": "H"},
        ],
        nrexcl=2,
        settles=(1, 0.09572, 0.15139),
    )
    itp = topology.write_itp(mt)
    assert "[ settles ]" not in itp
    assert "[ constraints ]" in itp
    assert "2     1" in itp and "2     3" in itp and "1     3" in itp


def test_ion_name_collision_with_mdff_is_disambiguated():
    """An mdff ligand named NA must not collide with a built-in Na+ ion."""
    raw = {
        "format": "moleditpy-mdff",
        "version": 1,
        "source": "test",
        "combination_rule": 2,
        "fudge_lj": 0.5,
        "fudge_qq": 0.8333,
        "molecule_types": [
            {
                "name": "NA",
                "exclusions_nrexcl": 3,
                "atoms": [
                    {"name": "C1", "element": "C", "type": "c3", "charge": 0.0, "mass": 12.011, "sigma": 0.34, "epsilon": 0.45},
                    {"name": "C2", "element": "C", "type": "c3", "charge": 0.0, "mass": 12.011, "sigma": 0.34, "epsilon": 0.45},
                ],
                "bonds": [{"i": 0, "j": 1, "r0": 0.15, "k": 250000.0}],
                "angles": [],
                "torsions": [],
                "constraints": [],
                "settles": [],
            }
        ],
        "system": [{"type": "NA", "atom_offset": 0, "count": 1}],
    }
    doc = mdff.parse_mdff(raw)
    model = system_model.build_system(
        ["C", "C", "Na"],
        [(0, 0, 0), (1.5, 0, 0), (8.0, 0, 0)],
        [(0, 1)],
        formal_charges=[0, 0, 1],
        infer_bonds=False,
    )
    topo = topology.build_topology(model, doc, "TIP3P")
    assert len(topo.blocks) == 2
    assert topo.blocks[0].moltype == "NA"
    assert topo.blocks[1].moltype != "NA"
    assert topo.moltypes[topo.blocks[1].moltype].source == "ion"


def test_gro_box_line_has_whitespace_between_large_numbers():
    box = np.diag([10000.0, 10000.0, 10000.0])  # 1000 nm
    line = md_cell.gro_box_line(box)
    assert len(line.split()) == 3


def test_grompp_command_passes_r_when_posres():
    cmd = gmx_check.grompp_command("gmx", "nvt", "conf.gro", posres=True)
    assert "-r" in cmd and "conf.gro" in cmd


def test_barostat_no_and_nstcalcenergy_divides_nstenergy():
    s = mdp.default_mdp_settings()
    s["barostat"] = "no"
    s["nstenergy"] = 75
    text = mdp.stage_mdp("md", s)
    assert "pcoupl                  = no" in text
    assert "nstcalcenergy           = 25" in text
