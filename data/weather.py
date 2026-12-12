"""Build a separate BOPTEST FMU with a new outdoor temperature and/or solar trace.

The physical model reads a Modelica TMY table. The forecast service reads a
different file. Rebuild the latter from the physical model's weather station.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

import numpy as np


def read_trace(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if ("time" not in names or len(names) < 2 or len(names) != len(set(names))
                or set(names) - {"time", "TDryBul", "HGloHor"}):
            raise ValueError("Expected time and at least one of TDryBul, HGloHor")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("Unexpected number of columns in weather trace")
    data = {k: np.array([float(row[k]) for row in rows]) for k in names}
    if not rows or not all(np.isfinite(v).all() for v in data.values()) or (np.diff(data["time"]) <= 0).any():
        raise ValueError("Provide finite data with strictly increasing timestamps")
    if "TDryBul" in data and ((data["TDryBul"] < 183) | (data["TDryBul"] > 353)).any():
        raise ValueError("TDryBul must be a dry bulb temperature in kelvin")
    if "HGloHor" in data and (data["HGloHor"] < 0).any():
        raise ValueError("HGloHor cannot be negative")
    return data


def update_table(raw, data):
    """Insert samples at their physical timestamps, preserving the site's calendar."""
    lines = raw.decode("latin1").splitlines()
    header = next(i for i, line in enumerate(lines) if line.strip().startswith("double "))
    start = next(i for i in range(header + 1, len(lines)) if lines[i].strip() and not lines[i].startswith("#"))
    original = np.loadtxt(lines[start:])
    if original.ndim != 2 or original.shape[1] != 30:
        raise ValueError("Expected a 30-column Modelica weather table")
    steps = np.diff(original[:, 0])
    if (steps <= 0).any() or np.median(steps) != 3600:
        raise ValueError("Expected one hourly, 30-column Modelica weather table")
    t = data["time"]
    # ReaderTMY3 evaluates the solar columns half an hour ahead of its clock.
    ts = t + 1800 if "HGloHor" in data else t
    old = original[:, 0]
    if t[0] < 0 or ts[-1] > old[-1]:
        raise ValueError("The requested series exceeds the weather table")
    # A table whose first record is labelled 01:00 needs a midnight anchor
    # once the reader sees shorter intervals. Retain its first record at both times.
    grid = np.unique(np.concatenate(([0.], old, t, ts)))
    table = np.column_stack([np.interp(grid, old, col) for col in original.T])
    table[:, 0] = grid
    if "TDryBul" in data:
        ind = np.searchsorted(grid, t)
        temp = data["TDryBul"] - 273.15
        # Preserve relative humidity. Recalculate the dew point with the Magnus approximation.
        rh = np.clip(table[ind, 3], .01, 100.)
        logp = np.log(rh / 100) + 17.625 * temp / (243.04 + temp)
        table[ind, 1] = temp
        table[ind, 2] = 243.04 * logp / (17.625 - logp)
    if "HGloHor" in data:
        # A global-only trace has no beam information. Use all-diffuse shortwave.
        ind = np.searchsorted(grid, ts)
        table[ind, 8] = table[ind, 10] = data["HGloHor"]
        table[ind, 9] = 0.
    lines[header], count = re.subn(r"\(\s*\d+\s*,\s*30\s*\)", f"({len(table)},30)", lines[header])
    if not count:
        raise ValueError("Unrecognized weather table header")
    out = io.StringIO()
    out.write("\n".join(lines[:start]) + "\n")
    np.savetxt(out, table, delimiter="\t", fmt="%.12g")
    return out.getvalue().encode("latin1")


def forecast(fmu, original, data):
    """Use the model's own reader, including its interpolation and radiation clock."""
    from pyfmi import load_fmu
    header = original.splitlines()[0].decode().split(",")
    clock = np.loadtxt(io.BytesIO(original), delimiter=",", skiprows=1, usecols=0)
    if header[0] != "time" or clock.size < 2 or clock[0] != 0 or not np.all(np.diff(clock) == clock[1]):
        raise ValueError("Expected a regular forecast table starting at zero")
    if not np.isin(data["time"], clock).all():
        raise ValueError("Override times must lie on the model forecast grid")
    model = load_fmu(str(fmu))
    outputs = model.get_model_variables(causality=3)  # FMI 2.0 output
    columns = []
    for label in header[1:]:
        suffix = "reaWea" + label[0].upper() + label[1:] + "_y"
        matches = [k for k in outputs if k.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(f"Expected one weather station output for {label}")
        columns.append(matches[0])
    options = model.simulate_options()
    options.update(ncp=len(clock) - 1, result_handling="memory", filter=columns)
    model.set_log_level(4)
    try:
        result = model.simulate(start_time=0., final_time=float(clock[-1]), options=options)
    except Exception as exc:
        raise RuntimeError("\n".join(model.get_log()[-12:])) from exc
    if not np.allclose(result["time"], clock, rtol=0, atol=1e-4):
        raise ValueError("Unexpected simulation clock")
    values = np.column_stack([clock] + [result[k] for k in columns])
    if not np.isfinite(values).all():
        raise ValueError("Invalid weather station output")
    errors = {}
    for key in data.keys() - {"time"}:
        observed = values[np.searchsorted(clock, data["time"]), header.index(key)]
        errors[key] = float(np.max(np.abs(observed - data[key])))
        if errors[key] > .01:
            raise ValueError(f"Weather station did not reproduce {key}, max error {errors[key]}")
    out = io.StringIO()
    np.savetxt(out, values, delimiter=",", header=",".join(header), comments="", fmt="%.12g")
    return out.getvalue().encode(), errors


def rewrite(source, dest, replacements):
    with ZipFile(source) as original, ZipFile(dest, "x") as variant:
        for info in original.infolist():
            value = replacements.get(info.filename)
            variant.writestr(info, original.read(info) if value is None else value)


def build(source, trace, output):
    source, trace, output = map(Path, (source, trace, output))
    if output.exists() or output.resolve() in (source.resolve(), trace.resolve()):
        raise FileExistsError(output)
    data = read_trace(trace)
    with ZipFile(source) as archive:
        members = archive.namelist()
        tables = [n for n in members if n.startswith("resources/") and n.lower().endswith(".mos")]
        if len(tables) != 1 or any(n.lower().endswith(".epw") for n in members):
            raise ValueError("Expected a single Modelica weather table and no separate EPW")
        if len(set(members)) != len(members):
            raise ValueError("Duplicate archive members")
        mos = tables[0]
        model_table = update_table(archive.read(mos), data)
        weather = archive.read("resources/weather.csv")
    with tempfile.TemporaryDirectory() as tmp:
        candidate = Path(tmp) / "candidate.fmu"
        rewrite(source, candidate, {mos: model_table})
        csv_data, errors = forecast(candidate, weather, data)
    rewrite(source, output, {mos: model_table, "resources/weather.csv": csv_data})
    files = {"source": source, "trace": trace, "output": output}
    return {"sha256": {key: hashlib.sha256(p.read_bytes()).hexdigest() for key, p in files.items()},
            "table": mos, "samples": len(data["time"]), "station_max_error": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.trace, args.output), indent=2))
