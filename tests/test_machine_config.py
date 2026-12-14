"""scripts/machine_config.py and configs/machines/*.yaml (issue #50)."""
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import machine_config as mc  # noqa: E402

CONFIGS = sorted((REPO / "configs").glob("*.yaml"))


@pytest.mark.parametrize("machine", ["r5", "devbox"])
def test_every_experiment_config_works_on_each_machine(machine):
    m = mc.load_machine(machine)
    for c in CONFIGS:
        assert mc.problems(m, c.stem, mc.experiment_config(m, c)) == [], c


def test_r5_settings():
    m = mc.load_machine("r5")
    assert (m["numa_node"], m["cores"], m["physical_cores"], m["cpu_quota"]) == (0, "0-9,20-29", 10, None)
    slow = mc.experiment_config(m, REPO / "configs/tool_slowdown.yaml")
    assert slow["cpu_infer"] == 8 and slow["levels"] == [0, 2, 4, 6, 8, "all"]
    cores = mc.experiment_config(m, REPO / "configs/sweep_cores.yaml")
    assert cores["sweep"] == {"param": "cpu_infer", "values": [2, 4, 6, 8, "all"]}  # dict merged, list replaced
    assert cores["conditions"][1] == {"tool": "vm", "threads": 4}                   # untouched keys stay


def test_devbox_base_configs_would_break_the_quota():
    """Why devbox needs its own file: the plain configs go over 16 CPUs there."""
    m = mc.load_machine("devbox")
    base = yaml.safe_load((REPO / "configs/tool_slowdown.yaml").read_text())
    bad = mc.problems(m, "tool_slowdown", base)
    assert bad and "above the CPU quota of 16" in bad[0]


def test_all_experiments_only_sets_keys_the_config_has(tmp_path):
    exp = tmp_path / "other.yaml"
    exp.write_text("runs: 5\n")
    assert mc.experiment_config(mc.load_machine("r5"), exp) == {"runs": 5}


def test_too_many_threads_for_the_node(tmp_path):
    m = mc.load_machine("r5")
    cfg = {"cpu_infer": 12, "levels": [0, 11]}
    bad = mc.problems(m, "x", cfg)
    assert any("cpu_infer 12" in b for b in bad) and any("tool size 11" in b for b in bad)


def test_env_lines_are_safe_to_eval(tmp_path):
    m = mc.load_machine("devbox")
    lines = mc.env_lines(m)
    assert "export TORCH_CUDA_ARCH_LIST='8.6;8.9'" in lines
    out = subprocess.run(["bash", "-c", "\n".join(lines) + "\necho $TORCH_CUDA_ARCH_LIST $CORES $CUDA_VISIBLE_DEVICES"],
                         capture_output=True, text=True, check=True).stdout
    assert out.strip() == "8.6;8.9 0-11,24-35 4"


def test_unset_gpu_is_not_exported(tmp_path):
    f = tmp_path / "m.yaml"
    f.write_text("machine: x\nnuma_node: 0\ncores: 0-3\nphysical_cores: 4\n")
    assert not any(x.startswith("export CUDA_VISIBLE_DEVICES") for x in mc.env_lines(mc.load_machine(str(f))))


@pytest.mark.parametrize("machine,gpu", [("r5", "3"), ("devbox", "4")])
def test_gpu_numbering_follows_nvidia_smi(machine, gpu):
    lines = mc.env_lines(mc.load_machine(machine))
    assert "export CUDA_DEVICE_ORDER=PCI_BUS_ID" in lines and f"export CUDA_VISIBLE_DEVICES={gpu}" in lines


def test_cli_config_writes_the_merged_file(tmp_path, capsys):
    out = tmp_path / "job" / "cfg.yaml"
    assert mc.main(["config", "r5", str(REPO / "configs/tool_slowdown.yaml"), "-o", str(out)]) == 0
    assert capsys.readouterr().out.strip() == str(out)
    text = out.read_text()
    assert text.startswith("# ") and yaml.safe_load(text)["cpu_infer"] == 8


def test_cli_config_refuses_a_config_that_cannot_work(tmp_path, capsys):
    bad = tmp_path / "custom.yaml"           # no override in devbox.yaml for this name
    bad.write_text("cpu_infer: auto\nlevels: [0, 8]\n")
    assert mc.main(["config", "devbox", str(bad)]) == 1  # 10 expert + 8 tool threads > 16
    assert "quota" in capsys.readouterr().err


def test_bad_machine_files(tmp_path):
    with pytest.raises(SystemExit, match="no machine file"):
        mc.load_machine("nosuch")
    f = tmp_path / "m.yaml"
    f.write_text("machine: x\nnuma_node: 0\ncores: 0 to 9\nphysical_cores: 10\n")
    with pytest.raises(SystemExit, match="not a CPU list"):
        mc.load_machine(str(f))
    f.write_text("machine: x\ncores: 0-9\n")
    with pytest.raises(SystemExit, match="missing numa_node, physical_cores"):
        mc.load_machine(str(f))
