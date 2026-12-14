"""bench/nsys_summary.py on hand-made nsys CSVs (every number by hand). No nsys needed."""
import csv
import gzip
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
ns = pytest.importorskip("nsys_summary")


def write_gpu(path, rows, title=True, gz=False):
    lines = (["** CUDA GPU Trace (cuda_gpu_trace):"] if title else []) + ['"Start (ns)","Duration (ns)","Strm","Name"']
    lines += [f'{int(s * 1e9)},{int(d * 1e9)},7,"{n}"' for s, d, n in rows]
    text = "\n".join(lines) + "\n"
    if gz:
        with gzip.open(str(path) + ".gz", "wt") as f:
            f.write(text)
    else:
        Path(path).write_text(text)


def test_busy_copies_and_overlap(tmp_path):
    pre = str(tmp_path / "decode")
    # kernels 0-1 s and 2-3 s; an H2D copy 0.5-2.5 s (1 s of it under a kernel); a D2H 3.5-4 s
    write_gpu(pre + "_cuda_gpu_trace.csv", [(0.0, 1.0, "marlin_gemm"), (2.0, 1.0, "marlin_gemm"),
                                            (0.5, 2.0, "[CUDA memcpy Host-to-Device]"),
                                            (3.5, 0.5, "[CUDA memcpy Device-to-Host]")], gz=True)
    Path(pre + "_nvtx_pushpop_trace.csv").write_text(
        '"Start (ns)","End (ns)","Name"\n0,2000000000,"none"\n2000000000,4000000000,"vm4"\n')
    assert ns.main([pre]) == 0
    rows = {r["range"]: r for r in csv.DictReader(open(pre + "_ranges.csv"))}
    a = rows["all"]
    assert float(a["wall_s"]) == pytest.approx(4.0) and float(a["kernel_busy_s"]) == pytest.approx(2.0)
    assert float(a["gpu_busy_frac"]) == pytest.approx(0.5)
    assert float(a["copy_s"]) == pytest.approx(2.5) and float(a["copy_h2d_s"]) == pytest.approx(2.0)
    assert float(a["copy_d2h_s"]) == pytest.approx(0.5) and float(a["copy_overlap_s"]) == pytest.approx(1.0)
    n, v = rows["none"], rows["vm4"]
    assert float(n["kernel_busy_s"]) == pytest.approx(1.0) and float(n["copy_s"]) == pytest.approx(1.5)
    assert float(n["copy_overlap_s"]) == pytest.approx(0.5)
    assert float(v["kernel_busy_s"]) == pytest.approx(1.0) and float(v["copy_overlap_s"]) == pytest.approx(0.5)
    tops = list(csv.DictReader(open(pre + "_top_kernels.csv")))
    t = [r for r in tops if r["range"] == "all"][0]
    assert t["kernel"] == "marlin_gemm" and int(t["calls"]) == 2 and float(t["total_ms"]) == pytest.approx(2000)


def test_old_report_names_and_no_nvtx(tmp_path):
    pre = str(tmp_path / "timeline")
    write_gpu(pre + "_gputrace.csv", [(0.0, 1.0, "k"), (0.5, 1.0, "k")], title=False)
    assert ns.main([pre]) == 0
    rows = list(csv.DictReader(open(pre + "_ranges.csv")))
    assert [r["range"] for r in rows] == ["all"] and float(rows[0]["kernel_busy_s"]) == pytest.approx(1.5)
    assert float(rows[0]["kernel_s_sum"]) == pytest.approx(2.0)


def test_missing_trace_is_an_error(tmp_path):
    assert ns.main([str(tmp_path / "nothing")]) == 1
