"""A plain-data view of the host molecule: atoms, bonds, fragments, residues.

Everything downstream (topology, .gro, index groups) works on this model, so
it can be tested without RDKit.  :func:`from_rdkit` is the only adapter.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .cell_model import normalize_element as normalize_symbol
from .elements import atomic_mass, bond_cutoff
from .ff_tables import (
    ION_ELEMENTS,
    ION_RESIDUE_NAMES,
    PROTEIN_RESIDUE_NAMES,
    WATER_RESIDUE_NAMES,
)

DEUTERIUM_MASS = 2.014


@dataclass
class Atom:
    element: str
    xyz: tuple[float, float, float]  # Angstrom
    name: str = ""
    resname: str = ""
    resnum: int = 0
    formal_charge: int = 0
    isotope_mass: float = 0.0  # amu, 0 for the natural element

    @property
    def mass(self) -> float:
        return self.isotope_mass or atomic_mass(self.element)


@dataclass
class Fragment:
    """One connected molecule, with its atoms in host order."""

    atoms: list[int]
    kind: str = "other"  # "water", "ion", "protein", "other"
    signature: tuple = ()

    @property
    def size(self) -> int:
        return len(self.atoms)


@dataclass
class SystemModel:
    atoms: list[Atom]
    bonds: list[tuple[int, int]] = field(default_factory=list)
    fragments: list[Fragment] = field(default_factory=list)
    has_residue_info: bool = False
    deuterium: int = 0  # atoms written as H
    bonds_guessed: bool = False  # from distances, the molecule had none

    @property
    def coords(self) -> np.ndarray:
        return np.array([a.xyz for a in self.atoms], dtype=float).reshape(-1, 3)

    @property
    def elements(self) -> list[str]:
        return [a.element for a in self.atoms]

    @property
    def net_charge(self) -> int:
        return sum(a.formal_charge for a in self.atoms)

    def neighbours(self) -> dict[int, list[int]]:
        table: dict[int, list[int]] = {i: [] for i in range(len(self.atoms))}
        for i, j in self.bonds:
            table[i].append(j)
            table[j].append(i)
        return table


def build_system(
    elements: Sequence[str],
    coords,
    bonds: Sequence[tuple[int, int]] = (),
    names: Sequence[str] | None = None,
    resnames: Sequence[str] | None = None,
    resnums: Sequence[int] | None = None,
    formal_charges: Sequence[int] | None = None,
    infer_bonds: bool = False,
    isotope_masses: Sequence[float] | None = None,
) -> SystemModel:
    """Make a :class:`SystemModel` and detect its fragments."""
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    if len(elements) != len(coords):
        raise ValueError("elements and coords differ in length")
    atoms = []
    for i, element in enumerate(elements):
        atoms.append(
            Atom(
                element=normalize_symbol(element),
                xyz=tuple(float(v) for v in coords[i]),
                name=(names[i] if names else "") or "",
                resname=(resnames[i] if resnames else "") or "",
                resnum=int(resnums[i]) if resnums else 0,
                formal_charge=int(formal_charges[i]) if formal_charges else 0,
                isotope_mass=float(isotope_masses[i]) if isotope_masses else 0.0,
            )
        )
    bond_list = sorted({(min(i, j), max(i, j)) for i, j in bonds if i != j})
    guessed = infer_bonds and not bond_list
    if guessed:
        bond_list = guess_bonds(atoms)
    model = SystemModel(
        atoms=atoms,
        bonds=bond_list,
        has_residue_info=bool(resnames) and any(r.strip() for r in resnames),
        bonds_guessed=guessed,
    )
    model.fragments = find_fragments(model)
    return model


def guess_bonds(atoms: Sequence[Atom], tolerance: float = 0.45) -> list[tuple[int, int]]:
    """Distance-based bonds (cell list), used only when the molecule has none."""
    coords = np.array([a.xyz for a in atoms], dtype=float)
    if len(coords) < 2:
        return []
    cell = 3.0
    keys = np.floor(coords / cell).astype(int)
    grid: dict[tuple[int, int, int], list[int]] = {}
    for idx, key in enumerate(map(tuple, keys)):
        grid.setdefault(key, []).append(idx)
    bonds = []
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    for i, key in enumerate(map(tuple, keys)):
        for dx, dy, dz in offsets:
            for j in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                if j <= i:
                    continue
                cutoff = bond_cutoff(atoms[i].element, atoms[j].element, tolerance)
                if np.sum((coords[i] - coords[j]) ** 2) <= cutoff * cutoff:
                    bonds.append((i, j))
    return sorted(bonds)


def find_fragments(model: SystemModel) -> list[Fragment]:
    """Connected components, ordered by their first atom; classify each."""
    n = len(model.atoms)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in model.bonds:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    groups: dict[int, list[int]] = {}
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    frag_bonds: dict[int, list[tuple[int, int]]] = {}
    for i, j in model.bonds:
        root = find(i)
        if root == find(j):
            frag_bonds.setdefault(root, []).append((i, j))
    fragments = []
    for root, members in groups.items():
        frag = Fragment(atoms=sorted(members))
        bonds = frag_bonds.get(root, ())
        frag.kind = classify(model, frag, bonds=bonds)
        frag.signature = signature(model, frag, bonds=bonds)
        fragments.append(frag)
    fragments.sort(key=lambda f: f.atoms[0])
    return fragments


def classify(model: SystemModel, fragment: Fragment, bonds: Sequence[tuple[int, int]] | None = None) -> str:
    atoms = [model.atoms[i] for i in fragment.atoms]
    elements = sorted(a.element for a in atoms)
    resnames = {a.resname.strip().upper() for a in atoms if a.resname.strip()}
    if elements == ["H", "H", "O"]:
        if bonds is None:
            members = set(fragment.atoms)
            bonded = {frozenset(b) for b in model.bonds if b[0] in members}
        else:
            bonded = {frozenset(b) for b in bonds}
        oxygen = next(i for i in fragment.atoms if model.atoms[i].element == "O")
        hydrogens = [i for i in fragment.atoms if model.atoms[i].element == "H"]
        if all(frozenset((oxygen, h)) in bonded for h in hydrogens):
            return "water"
        if resnames and resnames <= WATER_RESIDUE_NAMES:
            return "water"
    if len(atoms) == 1 and atoms[0].element in ION_ELEMENTS:
        if atoms[0].formal_charge != 0 or (resnames and resnames <= ION_RESIDUE_NAMES):
            return "ion"
        # A lone alkali/halide atom in an MD system is an ion in practice.
        return "ion"
    if resnames and resnames & PROTEIN_RESIDUE_NAMES:
        return "protein"
    return "other"


def signature(model: SystemModel, fragment: Fragment, bonds: Sequence[tuple[int, int]] | None = None) -> tuple:
    """Identity of a fragment for counting copies: elements in order, local
    bond graph, residue names, formal charges and isotopes.  Two fragments with the same
    signature can share one [ moleculetype ]."""
    local = {atom: k for k, atom in enumerate(fragment.atoms)}
    elements = tuple(model.atoms[i].element for i in fragment.atoms)
    charges = tuple(model.atoms[i].formal_charge for i in fragment.atoms)
    resnames = tuple(model.atoms[i].resname.strip() for i in fragment.atoms)
    isotopes = tuple(model.atoms[i].isotope_mass for i in fragment.atoms)
    if bonds is None:
        members = set(fragment.atoms)
        local_bonds = tuple(
            sorted((local[i], local[j]) for i, j in model.bonds if i in members and j in members)
        )
    else:
        local_bonds = tuple(sorted((local[i], local[j]) for i, j in bonds))
    return (elements, local_bonds, charges, resnames, isotopes)


def water_order(model: SystemModel, fragment: Fragment) -> list[int]:
    """Host indices of a water fragment in O, H, H order (SETTLE needs it)."""
    oxygen = [i for i in fragment.atoms if model.atoms[i].element == "O"]
    hydrogens = [i for i in fragment.atoms if model.atoms[i].element == "H"]
    return oxygen + hydrogens


def molecule_stamp(mol):
    """A value that changes with the atoms, bonds, coordinates or properties of the molecule."""
    if mol is None:
        return None
    from rdkit import Chem

    options = Chem.PropertyPickleOptions
    # Without private and computed properties: reading the molecule can add those.
    flags = int(options.MolProps) | int(options.AtomProps)
    flags |= int(getattr(options, "CoordsAsDouble", 0))
    return id(mol), hash(mol.ToBinary(flags))


def from_rdkit(mol, infer_bonds: bool = True) -> SystemModel:
    """Read the host RDKit molecule (needs a conformer)."""
    if mol is None:
        raise ValueError("No molecule is loaded.")
    if mol.GetNumConformers() == 0:
        raise ValueError("The molecule has no 3D coordinates. Generate 3D first.")
    conf = mol.GetConformer()
    elements, coords, names, resnames, resnums, charges = [], [], [], [], [], []
    isotope_masses = []
    has_info = False
    deuterium = 0
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        symbol = atom.GetSymbol()
        isotope_mass = float(atom.GetMass()) if atom.GetIsotope() else 0.0
        if atom.HasProp("custom_symbol"):
            custom = atom.GetProp("custom_symbol").strip()
            if custom and custom[:2].isalpha():
                symbol = normalize_symbol(custom)
                if custom == "D":
                    deuterium += 1
                    isotope_mass = DEUTERIUM_MASS
        deuterium += atom.GetAtomicNum() == 1 and atom.GetIsotope() == 2
        if atom.GetAtomicNum() == 0:
            raise ValueError(
                f"Atom {idx + 1} is a dummy/ghost atom; remove it before writing an MD input."
            )
        pos = conf.GetAtomPosition(idx)
        elements.append(symbol)
        isotope_masses.append(isotope_mass)
        coords.append((pos.x, pos.y, pos.z))
        charges.append(atom.GetFormalCharge())
        info = atom.GetPDBResidueInfo() if hasattr(atom, "GetPDBResidueInfo") else None
        if info is not None:
            has_info = True
            names.append(info.GetName().strip())
            resnames.append(info.GetResidueName().strip())
            resnums.append(info.GetResidueNumber())
        else:
            names.append("")
            resnames.append("")
            resnums.append(0)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    model = build_system(
        elements,
        coords,
        bonds,
        names=names,
        resnames=resnames if has_info else None,
        resnums=resnums if has_info else None,
        formal_charges=charges,
        infer_bonds=infer_bonds,
        isotope_masses=isotope_masses,
    )
    model.deuterium = deuterium
    return model
