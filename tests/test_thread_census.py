"""src/driver/thread_census.py with stand-ins for /proc."""
from src.driver import thread_census as tc


def reader(files):
    def read(path):
        if path not in files:
            raise OSError(path)          # as /proc does for a thread that ended
        return files[path]
    return read


def test_snapshot_and_delta():
    files = {"/proc/self/task/1/schedstat": "1000000000 0 1", "/proc/self/task/1/comm": "python\n",
             "/proc/self/task/2/schedstat": "500000000 0 1", "/proc/self/task/2/comm": "omp\n",
             "/proc/self/task/3/schedstat": "0 0 0", "/proc/self/task/3/comm": "py-thread\n"}
    aff = {1: {9}, 2: {9}, 3: {0, 1}}
    a = tc.snapshot(tids=lambda: [1, 2, 3], read=reader(files), affinity=aff.__getitem__)
    files["/proc/self/task/1/schedstat"] = "3000000000 0 1"
    files["/proc/self/task/2/schedstat"] = "2500000000 0 1"
    files["/proc/self/task/3/schedstat"] = "250000000 0 1"
    files["/proc/self/task/4/schedstat"] = "100000000 0 1"         # born during the turn
    files["/proc/self/task/4/comm"] = "cb\n"
    aff[4] = {9}
    b = tc.snapshot(tids=lambda: [1, 2, 3, 4, 5], read=reader(files), affinity=aff.__getitem__)  # 5 ended
    stats, names = tc.delta(a, b, self_tid=1, pinned=9, py=[1, 3])
    assert abs(stats["census_others_run_s"] - 2.35) < 1e-9
    assert abs(stats["census_py_run_s"] - 0.25) < 1e-9
    assert stats["census_pin_n"] == 2.0 and abs(stats["census_pin_run_s"] - 2.1) < 1e-9
    assert set(names) == {"omp", "cb"}
    stats, _ = tc.delta(a, b, self_tid=1, pinned=None, py=[])
    assert "census_pin_n" not in stats


def test_pinned_cpu_foreign_time_and_clock():
    stat = {"a": "cpu  1 1 1 1\ncpu9 100 0 50 900 0 5 5 0\ncpu29 10 0 0 990 0 0 0 0\n"}
    files = {"/sys/devices/system/cpu/cpu9/cpufreq/scaling_cur_freq": "2200000"}

    def read(path):
        if path == "/proc/stat":
            return stat["a"]
        if path in files:
            return files[path]
        raise OSError(path)
    pc = tc.PinnedCpu(9, 29, read=read, hz=100)
    pc.start()
    pc.sample()
    stat["a"] = "cpu  1 1 1 1\ncpu9 250 0 80 900 0 15 10 0\ncpu29 10 0 0 1090 0 0 0 0\n"
    out = pc.stop(self_run_s=1.5)
    # busy 150+30+10+5 = 195 jiffies = 1.95 s; irq 15 jiffies; foreign 1.95 - 1.5
    assert abs(out["census_cpu_busy_s"] - 1.95) < 1e-9 and abs(out["census_cpu_irq_s"] - 0.15) < 1e-9
    assert abs(out["census_cpu_foreign_s"] - 0.45) < 1e-9 and out["census_sib_busy_s"] == 0.0
    assert out["census_mhz_mean"] == 2200.0


def test_gc_timer():
    t = iter([1.0, 1.25, 2.0, 2.5])
    g = tc.GcTimer(clock=lambda: next(t))
    g("start", {})                      # off: ignored
    g.on = True
    g("start", {}); g("stop", {}); g("start", {}); g("stop", {})
    assert g.take() == {"census_gc_s": 0.75, "census_gc_n": 2.0}
