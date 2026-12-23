"""GROMACS .mdp files for the EM -> NVT -> NPT -> production chain."""

from __future__ import annotations

import math
import re

STAGES = ("em", "nvt", "npt", "md")
STAGE_TITLES = {
    "em": "Energy minimisation",
    "nvt": "NVT equilibration",
    "npt": "NPT equilibration",
    "md": "Production",
}

THERMOSTATS = ("V-rescale", "Nose-Hoover", "Berendsen")
BAROSTATS = ("C-rescale", "Parrinello-Rahman", "Berendsen", "no")
CONSTRAINTS = ("h-bonds", "none", "all-bonds", "h-angles")
EM_INTEGRATORS = ("steep", "cg", "l-bfgs")
MD_INTEGRATORS = ("md", "sd")
COULOMB = ("PME", "Reaction-Field", "Cut-off")
PCOUPLTYPES = ("isotropic", "semiisotropic", "anisotropic")


def default_mdp_settings() -> dict:
    return {
        "stages": {"em": True, "nvt": True, "npt": True, "md": True},
        "temperature": 300.0,
        "pressure": 1.0,
        "dt": 0.002,
        "em_integrator": "steep",
        "em_steps": 50000,
        "emtol": 1000.0,
        "emstep": 0.01,
        "nvt_steps": 50000,
        "npt_steps": 50000,
        "md_steps": 500000,
        "md_integrator": "md",
        "thermostat": "V-rescale",
        "tau_t": 0.1,
        "tau_t_sd": 1.0,
        "barostat": "C-rescale",
        "tau_p": 2.0,
        "pcoupltype": "isotropic",
        "compressibility": 4.5e-5,
        "constraints": "h-bonds",
        "coulombtype": "PME",
        "rcoulomb": 1.0,
        "rvdw": 1.0,
        "dispcorr": True,
        "nstxout_compressed": 5000,
        "nstenergy": 1000,
        "nstlog": 1000,
        "tc_grps_split": False,
        "posres": False,
        "extra": {"em": "", "nvt": "", "npt": "", "md": ""},
    }


def _fmt(value) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _rows(rows: list[tuple[str, object, str]]) -> list[str]:
    out = []
    for key, value, comment in rows:
        if key.startswith(";"):
            out.append(key)
            continue
        text = f"{key:<24s}= {_fmt(value)}"
        if comment:
            text = f"{text:<44s}; {comment}"
        out.append(text)
    return out


def _tc_groups(settings: dict, groups_present: dict[str, bool]) -> tuple[str, int]:
    if settings.get("tc_grps_split") and groups_present.get("Water_and_ions"):
        if groups_present.get("non-Water_and_ions"):
            return "Water_and_ions non-Water_and_ions", 2
        if groups_present.get("non-Water") and not groups_present.get("Ion"):
            return "Water_and_ions non-Water", 2
    return "System", 1


def _nonbonded(settings: dict) -> list[tuple[str, object, str]]:
    rows = [
        ("; Neighbour searching and non-bonded interactions", None, ""),
        ("cutoff-scheme", "Verlet", ""),
        ("nstlist", 10, "Verlet buffer adjusts this automatically"),
        ("pbc", "xyz", ""),
        ("coulombtype", settings["coulombtype"], ""),
        ("rcoulomb", float(settings["rcoulomb"]), "nm"),
        ("vdwtype", "Cut-off", ""),
        ("vdw-modifier", "Potential-shift", ""),
        ("rvdw", float(settings["rvdw"]), "nm"),
    ]
    if settings["coulombtype"] == "PME":
        rows += [("fourierspacing", 0.12, "nm"), ("pme-order", 4, "")]
    if settings["dispcorr"]:
        rows.append(("DispCorr", "EnerPres", "long-range dispersion correction"))
    return rows


def stage_barostat(stage: str, settings: dict) -> str:
    """The barostat one MD stage really uses."""
    barostat = settings["barostat"]
    if stage == "nvt" or barostat == "no":
        return "no"
    # C-rescale has no anisotropic coupling, so that type keeps Parrinello-Rahman.
    if stage == "npt" and barostat == "Parrinello-Rahman" and settings["pcoupltype"] != "anisotropic":
        return "C-rescale"
    return barostat


def _key(text: str) -> str:
    """An .mdp key as grompp compares it: case, '-' and '_' do not matter."""
    return re.sub(r"[-_]", "", text).strip().lower()


def _merge_extra(lines: list[str], extra: str) -> list[str]:
    """Add the user's lines; a key written above is replaced, because grompp refuses it twice."""
    given = {_key(line.partition("=")[0]) for line in _settings_lines(extra)}
    kept, defines = [], ""
    for line in lines:
        key = _key(line.partition("=")[0]) if line in _settings_lines(line) else ""
        if key and key in given:
            if key == "define":
                defines = line.partition("=")[2].partition(";")[0].strip()
            continue
        kept.append(line)
    added = []
    for line in extra.splitlines():
        if defines and _settings_lines(line) and _key(line.partition("=")[0]) == "define":
            name, _, value = line.partition("=")
            missing = [flag for flag in defines.split() if flag not in value.partition(";")[0].split()]
            line = f"{name.rstrip()} = {' '.join([*missing, value.strip()])}"
        added.append(line)
    return [*kept, "", "; User additions", *added]


def _settings_lines(text: str) -> list[str]:
    """The ``key = value`` lines of an .mdp text."""
    return [line for line in text.splitlines() if "=" in line.partition(";")[0]]


def stage_mdp(stage: str, settings: dict, groups_present=None, header: str = "",
              first_dynamics: bool | None = None) -> str:
    """Text of one .mdp file.

    ``first_dynamics`` marks the first MD stage of the chain, which generates
    velocities; later stages continue from the previous checkpoint.
    """
    if first_dynamics is None:
        first_dynamics = stage == "nvt"
    groups_present = groups_present or {}
    s = settings
    rows: list[tuple[str, object, str]] = []
    title = STAGE_TITLES[stage]
    lines = [f"; {title}"]
    if header:
        lines += [f"; {h}" for h in header.splitlines()]
    if stage == "em":
        if s["em_integrator"] in ("cg", "l-bfgs"):
            rows.append(("define", "-DFLEXIBLE", "rigid water/SETTLE is incompatible with cg/l-bfgs"))
        rows += [
            ("integrator", s["em_integrator"], ""),
            ("nsteps", int(s["em_steps"]), "maximum number of minimisation steps"),
            ("emtol", float(s["emtol"]), "kJ/mol/nm, stop when Fmax < emtol"),
            ("emstep", float(s["emstep"]), "nm, initial step size"),
            ("nstenergy", 500, ""),
            ("nstlog", 500, ""),
        ]
        rows += _nonbonded(s)
        rows += [("constraints", "none", "unconstrained minimisation")]
    else:
        nsteps = int(s[f"{stage}_steps"])
        dt = float(s["dt"])
        tc, ngroups = _tc_groups(s, groups_present)
        integrator = s["md_integrator"]
        rows += [
            ("integrator", integrator, ""),
            ("nsteps", nsteps, f"{nsteps * dt / 1000.0:g} ns"),
            ("dt", dt, "ps"),
        ]
        if s.get("posres") and stage in ("nvt", "npt"):
            rows.insert(0, ("define", "-DPOSRES", "position restraints from posre.itp"))
        nstenergy = int(s["nstenergy"])
        nstcalcenergy = math.gcd(nstenergy, 100) if nstenergy > 0 else 100
        rows += [
            ("; Output", None, ""),
            ("nstxout-compressed", int(s["nstxout_compressed"]), "xtc frames"),
            ("nstenergy", nstenergy, ""),
            ("nstlog", int(s["nstlog"]), ""),
            ("nstcalcenergy", nstcalcenergy, ""),
        ]
        rows += _nonbonded(s)
        rows += [
            ("; Bonds", None, ""),
            ("constraints", s["constraints"], ""),
            ("constraint-algorithm", "lincs", ""),
            ("lincs-order", 4, ""),
            ("lincs-iter", 1, ""),
            ("; Temperature coupling", None, ""),
        ]
        if integrator == "sd":
            rows += [("tc-grps", tc, ""), ("tau-t", " ".join([f"{float(s['tau_t_sd']):g}"] * ngroups), "ps, sd friction"),
                     ("ref-t", " ".join([f"{float(s['temperature']):g}"] * ngroups), "K")]
        else:
            rows += [("tcoupl", s["thermostat"], ""), ("tc-grps", tc, ""),
                     ("tau-t", " ".join([f"{float(s['tau_t']):g}"] * ngroups), "ps"),
                     ("ref-t", " ".join([f"{float(s['temperature']):g}"] * ngroups), "K")]
        rows.append(("; Pressure coupling", None, ""))
        barostat = stage_barostat(stage, s)
        if barostat == "no":
            rows.append(("pcoupl", "no", "constant volume"))
        else:
            if barostat != s["barostat"]:
                rows.append(("; Parrinello-Rahman is unstable far from equilibrium; C-rescale used here", None, ""))
            rows += [
                ("pcoupl", barostat, ""),
                ("pcoupltype", s["pcoupltype"], ""),
                ("tau-p", float(s["tau_p"]), "ps"),
                ("ref-p", _pressures(s), "bar"),
                ("compressibility", _compress(s), "1/bar (water)"),
                ("refcoord-scaling", "com", ""),
            ]
        rows.append(("; Velocities", None, ""))
        if first_dynamics:
            rows += [("continuation", "no", "first dynamics run"),
                     ("gen-vel", "yes", ""), ("gen-temp", float(s["temperature"]), "K"),
                     ("gen-seed", -1, "random seed")]
        else:
            rows += [("continuation", "yes", "continue from the previous stage"),
                     ("gen-vel", "no", "")]
    lines += _rows([r for r in rows])
    extra = (s.get("extra") or {}).get(stage, "").strip()
    if extra:
        lines = _merge_extra(lines, extra)
    return "\n".join(lines) + "\n"


def _pressures(s) -> str:
    count = {"isotropic": 1, "semiisotropic": 2, "anisotropic": 6}[s["pcoupltype"]]
    if s["pcoupltype"] == "anisotropic":
        return " ".join([f"{float(s['pressure']):g}"] * 3 + ["0", "0", "0"])
    return " ".join([f"{float(s['pressure']):g}"] * count)


def _compress(s) -> str:
    value = f"{float(s['compressibility']):g}"
    if s["pcoupltype"] == "anisotropic":
        return " ".join([value] * 3 + ["0", "0", "0"])
    if s["pcoupltype"] == "semiisotropic":
        return f"{value} {value}"
    return value


def enabled_stages(settings: dict) -> list[str]:
    flags = settings.get("stages") or {}
    return [stage for stage in STAGES if flags.get(stage, True)]


def setting_errors(settings: dict) -> list[str]:
    """Combinations no GROMACS version runs."""
    coupled = [s for s in enabled_stages(settings) if s != "em" and stage_barostat(s, settings) == "C-rescale"]
    if coupled and settings["pcoupltype"] == "anisotropic":
        return [
            (
                "C-rescale has no anisotropic pressure coupling in GROMACS; choose the "
                "Parrinello-Rahman barostat, or isotropic or semiisotropic coupling."
            )
        ]
    return []


def grompp_warnings(settings: dict, net_charge: float = 0.0) -> list[str]:
    """Settings that work but that grompp warns about, so ``-maxwarn 0`` stops the run script."""
    dynamics = [s for s in enabled_stages(settings) if s != "em"]
    found = []
    if net_charge and settings["coulombtype"] == "PME":
        found.append("a net charge with PME (a uniform background neutralises it)")
    if dynamics and settings["thermostat"] == "Berendsen" and settings["md_integrator"] != "sd":
        found.append("the Berendsen thermostat")
    if any(stage_barostat(s, settings) == "Berendsen" for s in dynamics):
        found.append("the Berendsen barostat")
    if dynamics and stage_barostat(dynamics[0], settings) == "Parrinello-Rahman":
        found.append("Parrinello-Rahman in the first MD stage, where velocities are generated")
    return found


def check_settings(settings: dict, min_box_width_nm: float = 0.0) -> list[str]:
    """Problems grompp would complain about, found early."""
    problems = []
    cutoff = max(float(settings["rcoulomb"]), float(settings["rvdw"]))
    # grompp adds 5 % to the pair list of a minimisation.
    reach = cutoff * 1.05 if "em" in enabled_stages(settings) else cutoff
    if min_box_width_nm and reach * 2.0 >= min_box_width_nm:
        extra = f", {reach:g} nm with the list buffer of the minimisation" if reach > cutoff else ""
        problems.append(
            f"The cut-off ({cutoff:g} nm{extra}) is more than half the smallest box width "
            f"({min_box_width_nm:.3f} nm); grompp will refuse it. Enlarge the box or reduce the cut-off."
        )
    if settings["coulombtype"] == "PME" and abs(float(settings["rcoulomb"]) - float(settings["rvdw"])) > 1e-9:
        problems.append("With the Verlet scheme and PME, rcoulomb and rvdw should be equal.")
    if settings["coulombtype"] == "Cut-off":
        problems.append("Plain Cut-off electrostatics with Verlet triggers a grompp warning; prefer PME or Reaction-Field.")
    if settings.get("thermostat") == "Berendsen" and settings.get("md_integrator") != "sd":
        problems.append("Berendsen thermostat does not sample the canonical ensemble and triggers a grompp warning; prefer V-rescale.")
    if settings.get("barostat") == "Berendsen":
        problems.append("Berendsen barostat is deprecated and triggers a grompp warning; prefer C-rescale or Parrinello-Rahman.")
    if settings.get("thermostat") == "Nose-Hoover" and settings.get("md_integrator") != "sd":
        dt = float(settings["dt"])
        tau_t = float(settings["tau_t"])
        if dt > 0 and tau_t < 10.0 * dt * 10:
            problems.append("Nose-Hoover with small tau_t (< 10 * nstlist * dt) may trigger a grompp warning; increase tau_t or use V-rescale.")
    if float(settings["dt"]) > 0.0011 and settings["constraints"] == "none":
        problems.append("A 2 fs time step needs constraints = h-bonds (or a smaller dt).")
    if float(settings["dt"]) > 0.0041:
        problems.append("Time steps above 4 fs are unstable without hydrogen mass repartitioning.")
    return problems
