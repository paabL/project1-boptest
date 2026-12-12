"""Fast unit tests for the weather table and the archive boundary (no PyFMI)."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from data import weather


def sample_table(first=0):
    text = io.StringIO()
    text.write("#1\ndouble tab1(5,30)\n#LOCATION,Test\n")
    data = np.zeros((5, 30))
    data[:, 0] = first + 3600 * np.arange(5)
    data[:, 1:4] = [15, 8, 60]
    np.savetxt(text, data)
    return text.getvalue().encode()


class WeatherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "stock.fmu"
        self.output = self.folder / "variant.fmu"
        self.trace = self.folder / "conditions.csv"
        self.trace.write_text("time,TDryBul,HGloHor\n3600,268.15,0\n5400,275.15,125\n")
        with ZipFile(self.source, "w") as f:
            f.writestr("resources/0/test.mos", sample_table())
            f.writestr("resources/weather.csv", b"old forecast")
            f.writestr("binaries/linux64/model.so", b"original binary")
            f.writestr("resources/occupancy.csv", b"original schedule")

    def test_clock_and_columns(self):
        data = weather.read_trace(self.trace)
        for first in (0, 3600):
            raw = weather.update_table(sample_table(first), data)
            table = np.loadtxt(io.BytesIO(raw), skiprows=2)
            self.assertTrue((np.diff(table[:, 0]) > 0).all())
            self.assertEqual(table[0, 0], 0.)
            self.assertIn(f"double tab1({len(table)},30)".encode(), raw)
            i, j = np.searchsorted(table[:, 0], data["time"])
            np.testing.assert_allclose(table[[i, j], 1], [-5., 2.])
            self.assertTrue((table[[i, j], 2] < table[[i, j], 1]).all())
            np.testing.assert_allclose(table[table[:, 0] == 7200, 8:11], [[125., 0., 125.]])

    def test_one_channel_preserves_the_other(self):
        for label, value, unchanged in (("TDryBul", 289, 8), ("HGloHor", 90, 1)):
            self.trace.write_text(f"time,{label}\n3600,{value}\n")
            raw = weather.update_table(sample_table(), weather.read_trace(self.trace))
            actual = np.loadtxt(io.BytesIO(raw), skiprows=2)
            old = np.loadtxt(io.BytesIO(sample_table()), skiprows=2)
            np.testing.assert_array_equal(actual[np.isin(actual[:, 0], old[:, 0]), unchanged], old[:, unchanged])

    def test_invalid_inputs(self):
        for body in ("time,TDryBul\n0,20", "time,HGloHor\n0,-2", "time,TDryBul\n0,nan",
                     "time,TDryBul\n0,270\n0,275", "time,temperature\n0,283"):
            self.trace.write_text(body + "\n")
            with self.assertRaises(ValueError):
                weather.read_trace(self.trace)
        self.trace.write_text("time,HGloHor\n14400,10\n")
        with self.assertRaises(ValueError):
            weather.update_table(sample_table(), weather.read_trace(self.trace))

    def test_only_the_two_weather_resources_change(self):
        before = self.source.read_bytes()
        with patch.object(weather, "forecast", return_value=(b"new forecast", {"TDryBul": 0.})):
            report = weather.build(self.source, self.trace, self.output)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(report["samples"], 2)
        with ZipFile(self.source) as a, ZipFile(self.output) as b:
            self.assertEqual(a.namelist(), b.namelist())
            self.assertEqual(b.read("resources/weather.csv"), b"new forecast")
            self.assertEqual([n for n in a.namelist() if a.read(n) != b.read(n)],
                             ["resources/0/test.mos", "resources/weather.csv"])
        with self.assertRaises(FileExistsError):
            weather.build(self.source, self.trace, self.source)

    def test_failed_forecast_does_not_publish_a_variant(self):
        with patch.object(weather, "forecast", side_effect=ValueError("station mismatch")):
            with self.assertRaisesRegex(ValueError, "station mismatch"):
                weather.build(self.source, self.trace, self.output)
        self.assertFalse(self.output.exists())

    def test_reject_mixed_energyplus_resources(self):
        with ZipFile(self.source, "a") as z:
            z.writestr("resources/second.epw", b"more weather")
        with self.assertRaisesRegex(ValueError, "EPW"):
            weather.build(self.source, self.trace, self.output)


if __name__ == "__main__":
    unittest.main()
