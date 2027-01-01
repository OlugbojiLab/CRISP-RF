"""Command-line tests: version and an offline run from a JSON config."""

import json
from pathlib import Path

import pytest
from conftest import EXAMPLES

from crisprf import __version__
from crisprf.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert __version__ in out


def test_no_command_prints_help(capsys):
    assert main([]) == 1
    assert "usage:" in capsys.readouterr().out


def test_run_json_config(tmp_path, capsys):
    cfg = {
        "name": "kmbl",
        "output_dir": str(tmp_path),
        "source": {"rf_file": str(EXAMPLES / "kmbl_gji_fig7_gather.mat")},
        "params": {"filter_twin": None},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert main(["run", str(path)]) == 0
    out = capsys.readouterr().out
    assert "receiver functions:" in out
    assert Path(tmp_path / "kmbl_RF.mat").is_file()
    assert Path(tmp_path / "kmbl_params.json").is_file()


def test_run_crust_option(tmp_path):
    cfg = {
        "name": "crust",
        "output_dir": str(tmp_path),
        "source": {"rf_file": str(EXAMPLES / "kmbl_gji_fig7_gather.mat")},
        "params": {"filter_twin": None},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    crust = json.dumps({"H": [31.0, 34.0, 0.0], "Vp": [6.4, 8.1, 8.0],
                        "Vs": [3.85, 4.5, 4.3]})
    assert main(["run", str(path), "--crust", crust]) == 0
    record = json.loads(Path(tmp_path / "crust_params.json").read_text(encoding="utf-8"))
    assert record["figure"]["crust"]["target"] == 1
    assert record["figure"]["crust"]["H"] == [31.0, 34.0, 0.0]


def test_run_lam_frac_json_config_reports_the_penalty(tmp_path, capsys):
    cfg = {
        "name": "kmbl_frac",
        "output_dir": str(tmp_path),
        "source": {"rf_file": str(EXAMPLES / "kmbl_gji_fig7_gather.mat")},
        "params": {"filter_twin": None, "solver": "srtfista",
                   "lam_frac": 0.05, "seed": 1},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert main(["run", str(path)]) == 0
    capsys.readouterr()
    record = json.loads(Path(tmp_path / "kmbl_frac_params.json").read_text(encoding="utf-8"))
    assert record["filter"]["lam_frac"] == 0.05
    assert record["filter"]["lam"] > 0.0
