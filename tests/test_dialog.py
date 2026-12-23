"""Real-PySide6 dialog tests (offscreen)."""

import json
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
Chem = pytest.importorskip("rdkit.Chem")
from conftest import flush_qt
from PySide6.QtCore import QEvent
from rdkit.Chem import AllChem

import gromacs_input_generator as plugin
from gromacs_input_generator import main_dialog
from gromacs_input_generator.md_cell import cell_to_json

EXAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples",
                       "ethanol_water_nacl.mdff.json")


def _example_mol():
    parts = [Chem.AddHs(Chem.MolFromSmiles(s)) for s in ("CCO", "O", "O")]
    parts += [Chem.MolFromSmiles("[Na+]"), Chem.MolFromSmiles("[Cl-]")]
    mol = parts[0]
    for part in parts[1:]:
        mol = Chem.CombineMols(mol, part)
    AllChem.EmbedMolecule(mol, randomSeed=11)
    return mol


@pytest.fixture
def presets_file(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    monkeypatch.setattr(main_dialog, "SETTINGS_FILE", str(path))
    return path


@pytest.fixture
def dialog(qapp, presets_file):
    mol = _example_mol()
    settings = plugin.get_default_settings()
    marks = []
    dlg = main_dialog.GromacsInputDialog(persistent_settings=settings, get_molecule=lambda: mol,
                                         mark_modified=lambda: marks.append(1))
    dlg.marks = marks
    dlg.mol = mol
    yield dlg
    plugin.remembered_cell.clear()
    flush_qt(qapp)


def _files(dlg):
    return [dlg.file_combo.itemText(i) for i in range(dlg.file_combo.count())]


def test_opens_with_a_preview_and_does_not_mark_the_project(dialog):
    assert "conf.gro" in _files(dialog) and "topol.top" in _files(dialog)
    assert "17 atoms" in dialog.system_label.text()
    assert dialog.mol_table.rowCount() == 4
    assert dialog.marks == []
    dialog.file_combo.setCurrentIndex(_files(dialog).index("topol.top"))
    assert "[ molecules ]" in dialog.preview.toPlainText()


def test_settings_round_trip(dialog):
    settings = dialog.read_settings()
    settings["water_model"] = "SPC/E"
    settings["box_source"] = "lengths"
    settings["lengths"] = [4.0, 4.5, 5.0]
    settings["mdp"]["temperature"] = 310.0
    settings["mdp"]["extra"]["md"] = "nstxout = 0"
    dialog.apply_settings(settings)
    again = dialog.read_settings()
    assert again["water_model"] == "SPC/E" and again["box_source"] == "lengths"
    assert again["lengths"] == [4.0, 4.5, 5.0]
    assert again["mdp"]["temperature"] == 310.0
    assert again["mdp"]["extra"]["md"] == "nstxout = 0"


def test_user_change_updates_persistent_settings_and_marks_modified(dialog):
    dialog.temp_spin.setValue(320.0)
    dialog.update_preview()
    assert dialog.persistent_settings["mdp"]["temperature"] == 320.0
    assert dialog.marks
    assert "ref-t                   = 320" in dialog.bundle.files["nvt.mdp"]


def test_mdff_file_is_used(dialog):
    dialog.mdff_edit.setText(EXAMPLE)
    dialog.update_preview()
    assert "ETH.itp" in _files(dialog)
    assert "Types: ETH, SOL, NA, CL" in dialog.mdff_label.text()
    dialog.mdff_edit.setText(EXAMPLE + ".missing")
    dialog.update_preview()
    assert "not found" in dialog.messages.toPlainText()
    assert not dialog.save_btn.isEnabled()  # not silently replaced by the built-in tables
    dialog.mdff_edit.setText("")
    dialog.update_preview()
    assert dialog.save_btn.isEnabled()


def test_sd_and_restraint_fields(dialog):
    settings = dialog.read_settings()
    settings["mdp"].update(md_integrator="sd", tau_t_sd=2.0, posres=True)
    settings["posres_types"] = "ETH"
    dialog.apply_settings(settings)
    assert dialog.read_settings() == settings
    assert dialog.tau_t_sd_spin.isEnabled() and not dialog.tau_t_spin.isEnabled()
    assert dialog.posres_types_edit.isEnabled()


def test_cell_property_and_remembered_cell(dialog):
    dialog.mol.SetProp("moleditpy_cell", cell_to_json([[30, 0, 0], [0, 31, 0], [0, 0, 32]]))
    dialog.update_preview()
    assert "cell from moleditpy_cell" in dialog.system_label.text()
    assert dialog.bundle.files["conf.gro"].splitlines()[-1].split() == ["3.00000", "3.10000", "3.20000"]
    # an undo snapshot drops the property: the remembered cell takes over
    dialog.mol.ClearProp("moleditpy_cell")
    dialog.update_preview()
    assert "remembered" in dialog.messages.toPlainText()


def test_no_molecule(qapp, presets_file):
    dlg = main_dialog.GromacsInputDialog(get_molecule=lambda: None)
    assert dlg.system_label.text() == "No molecule is loaded."
    assert not dlg.save_btn.isEnabled() or dlg.bundle is None
    dlg.close()


def test_presets(dialog, presets_file, monkeypatch):
    dialog.temp_spin.setValue(350.0)
    monkeypatch.setattr(main_dialog.QInputDialog, "getText", lambda *a, **k: ("hot", True))
    dialog.save_preset()
    assert presets_file.exists()
    assert main_dialog.load_presets()["hot"]["mdp"]["temperature"] == 350.0
    dialog.preset_combo.setCurrentIndex(dialog.preset_combo.findData("builtin:Default"))
    dialog.apply_preset()
    assert dialog.temp_spin.value() == 300.0
    dialog.preset_combo.setCurrentIndex(dialog.preset_combo.findData("user:hot"))
    dialog.apply_preset()
    assert dialog.temp_spin.value() == 350.0
    dialog.delete_preset()
    assert "hot" not in main_dialog.load_presets()


def test_quick_test_preset_keeps_the_force_field_file(dialog):
    dialog.mdff_edit.setText(EXAMPLE)
    dialog.preset_combo.setCurrentIndex(dialog.preset_combo.findData("builtin:Quick test (10 ps per stage)"))
    dialog.apply_preset()
    assert dialog.md_steps_spin.value() == 5000
    assert dialog.mdff_edit.text() == EXAMPLE


def test_save_files(dialog, tmp_path):
    written = dialog.save_files(str(tmp_path))
    names = sorted(os.path.basename(p) for p in written)
    assert "conf.gro" in names and "run.sh" in names
    assert (tmp_path / "topol.top").read_text(encoding="utf-8").startswith("; Generated by MoleditPy")


def test_extra_lines_per_stage(dialog):
    dialog.extra_stage_combo.setCurrentIndex(3)  # md
    dialog.extra_edit.setPlainText("nstxout = 0")
    dialog.extra_stage_combo.setCurrentIndex(0)  # em
    assert dialog.extra_edit.toPlainText() == ""
    dialog.update_preview()
    assert dialog.bundle.files["md.mdp"].rstrip().endswith("nstxout = 0")


def _assert_tabs_scroll_and_ignore_the_wheel(dlg):
    """Long settings tabs scroll (the dialog fits a laptop screen) and an unfocused
    field does not change when the wheel scrolls over it."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import (
        QAbstractSpinBox,
        QApplication,
        QDoubleSpinBox,
        QScrollArea,
        QSpinBox,
    )

    assert dlg.minimumSizeHint().height() < 600
    pages = [a.widget() for a in dlg.findChildren(QScrollArea) if a.widget() is not None]
    assert len(pages) >= 3
    spins = [
        s
        for page in pages
        for s in page.findChildren(QAbstractSpinBox)
        if isinstance(s, (QSpinBox, QDoubleSpinBox))
        and s.isEnabled()
        and s.value() < s.maximum()
    ]
    spin = spins[0]
    assert spin.focusPolicy() == Qt.FocusPolicy.StrongFocus
    before = spin.value()
    event = QWheelEvent(
        QPointF(5, 5),
        QPointF(5, 5),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(spin, event)
    assert spin.value() == before


def test_settings_tabs_scroll_and_ignore_the_wheel(dialog):
    _assert_tabs_scroll_and_ignore_the_wheel(dialog)


def _asymmetric_structure():
    """What the CIF Viewer holds of a CIF it could not expand."""
    atom = SimpleNamespace(label="Na1", element="Na", fract=(0.0, 0.0, 0.0), occupancy=1.0)
    return SimpleNamespace(
        name="nacl", lattice=[[28.0, 0, 0], [0, 28.0, 0], [0, 0, 28.0]], atoms=(atom,),
        cell_lengths=(28.0, 28.0, 28.0), cell_angles=(90.0, 90.0, 90.0),
        space_group="F m -3 m", is_asymmetric_unit_only=True,
    )


def _gro_x(text):
    return float(text.splitlines()[2][20:28])


def test_preview_follows_a_molecule_edited_in_place(dialog):
    before = _gro_x(dialog.bundle.files["conf.gro"])
    conformer = dialog.mol.GetConformer()
    x, y, z = conformer.GetAtomPosition(0)
    dialog.mol.SetProp("moleditpy_cell", cell_to_json([[30, 0, 0], [0, 30, 0], [0, 0, 30]]))
    dialog.update_preview()
    boxed = _gro_x(dialog.bundle.files["conf.gro"])
    conformer.SetAtomPosition(0, (x + 0.5, y, z))
    dialog.show()
    dialog.follow_molecule()
    assert _gro_x(dialog.bundle.files["conf.gro"]) == pytest.approx(boxed + 0.05, abs=2e-3)
    assert before != boxed


def test_returning_to_the_dialog_reads_the_edited_molecule_once(dialog, qapp, monkeypatch):
    dialog.show()
    dialog.activateWindow()
    qapp.processEvents()
    calls = []
    update = dialog.update_preview
    monkeypatch.setattr(dialog, "update_preview", lambda: (calls.append(1), update()))
    monkeypatch.setattr(dialog, "isActiveWindow", lambda: True)
    qapp.sendEvent(dialog, QEvent(QEvent.Type.ActivationChange))
    assert calls == []
    dialog.mol.GetConformer().SetAtomPosition(0, (1.0, 2.0, 3.0))
    qapp.sendEvent(dialog, QEvent(QEvent.Type.ActivationChange))
    qapp.sendEvent(dialog, QEvent(QEvent.Type.ActivationChange))
    assert calls == [1]


def test_box_of_an_unexpanded_crystal_is_warned_about(dialog):
    holder = SimpleNamespace(structure=_asymmetric_structure())
    dialog.get_cif_viewer = lambda: holder
    dialog.update_preview()
    assert "only the asymmetric unit" in dialog.messages.toPlainText()
    holder.structure.is_asymmetric_unit_only = False
    dialog.update_preview()
    assert "only the asymmetric unit" not in dialog.messages.toPlainText()


def test_deuterium_mass_is_warned_about(dialog):
    assert "deuterium" not in dialog.messages.toPlainText()
    hydrogen = next(a for a in dialog.mol.GetAtoms() if a.GetSymbol() == "H")
    hydrogen.SetProp("custom_symbol", "D")
    dialog.refresh_molecule()
    assert "1 deuterium atom(s)" in dialog.messages.toPlainText()


def test_crystal_shown_by_another_generator_keeps_its_cell(qapp, presets_file):
    from gromacs_input_generator import cell_preview
    from gromacs_input_generator.cell_model import make_supercell, parse_cif

    cif = """data_kcl
_cell_length_a 20.0
_cell_length_b 21.0
_cell_length_c 22.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
K1 K 0 0 0
Cl1 Cl 0.5 0.5 0.5
"""
    mol = cell_preview.build_molecule(make_supercell(parse_cif(cif), (2, 1, 1)))
    dlg = main_dialog.GromacsInputDialog(get_molecule=lambda: mol)
    box = dlg.bundle.files["conf.gro"].splitlines()[-1].split()
    assert box == ["4.00000", "2.10000", "2.20000"]
    dlg.close()
    plugin.remembered_cell.clear()


def _asymmetric_preview():
    """The preview another generator draws of a CIF it could not expand."""
    from gromacs_input_generator import cell_preview
    from gromacs_input_generator.cell_model import cell_from_viewer_structure

    cell = cell_from_viewer_structure(_asymmetric_structure(), expand_asymmetric=False)
    return cell_preview.build_molecule(cell)


def test_warning_of_a_previewed_crystal_is_shown(qapp, presets_file):
    mol = _asymmetric_preview()
    dlg = main_dialog.GromacsInputDialog(get_molecule=lambda: mol)
    assert "asymmetric unit" in dlg.messages.toPlainText()
    mol.ClearProp("moleditpy_cell")  # as an undo does
    dlg.refresh_molecule()
    assert "asymmetric unit" in dlg.messages.toPlainText()
    dlg.close()
    plugin.remembered_cell.clear()


def test_slab_of_an_incomplete_crystal_is_warned_about():
    from gromacs_input_generator import md_cell as cells

    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    record = {"lattice": [[9, 0, 0], [0, 9, 0], [0, 0, 30]], "pbc": [True, True, False]}
    assert cells.crystal_warnings(mol, json.dumps(record)) == []
    warnings = cells.crystal_warnings(mol, json.dumps({**record, "incomplete": True}))
    assert "asymmetric unit" in warnings[0]
