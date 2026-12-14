"""src/driver/smt_probe.py on hand-made /proc and sysfs text (every number by hand). No Linux needed."""
import math

import pytest

from src.driver import smt_probe as sp


def stat_line(cpu, comm="python"):
    # fields 3..52 after "pid (comm) "; field 39 (processor) is index 36 of them
    rest = ["S"] + ["0"] * 35 + [str(cpu)] + ["0"] * 13
    return f"1234 ({comm}) " + " ".join(rest)


def proc_stat(per_cpu):
    """per_cpu: {cpu: (busy, idle)} jiffies; busy goes in the user field."""
    lines = ["cpu  0 0 0 0 0 0 0 0 0 0"]
    lines += [f"cpu{c} {b} 0 0 {i} 0 0 0 0 0 0" for c, (b, i) in sorted(per_cpu.items())]
    return "\n".join(lines) + "\nintr 0\n"


def test_parsers():
    assert sp.last_cpu(stat_line(7)) == 7
    assert sp.last_cpu(stat_line(3, comm="a (b) c")) == 3        # comm with spaces and parentheses
    assert sp.parse_cpu_list("0,20") == [0, 20] and sp.parse_cpu_list("4-5\n") == [4, 5]
    assert sp.cpu_times(proc_stat({0: (10, 30), 20: (5, 5)})) == {0: (10, 40), 20: (5, 10)}


class Fake:
    def __init__(self):
        self.cpu, self.times, self.tasks = 0, {0: (0, 0), 20: (0, 0)}, []

    def read(self, path):
        if path == "/proc/thread-self/stat":
            return stat_line(self.cpu)
        if path == "/proc/stat":
            return proc_stat({c: (b, t - b) for c, (b, t) in self.times.items()})
        if path.endswith("thread_siblings_list"):
            return {0: "0,20", 20: "0,20"}[int(path.split("cpu")[-1].split("/")[0])]
        raise OSError(path)

    def advance(self, sib_busy, total=100):
        b, t = self.times[20]
        self.times[20] = (b + sib_busy, t + total)


def test_steps_are_classed_by_what_the_sibling_ran():
    f = Fake()
    p = sp.SmtProbe(read=f.read, task_stats=lambda: f.tasks, self_tid=lambda: 1)
    p.start()
    f.advance(10)                                   # 10% busy: idle
    p.step(200.0)
    f.advance(90)
    f.tasks = [stat_line(20)]                       # one of our threads last ran on the sibling
    p.step(300.0)
    f.advance(80)
    f.tasks = [stat_line(5)]                        # busy, none of ours there: a tool
    p.step(500.0)
    f.cpu = 20                                      # moved to the sibling; its sibling is 0 (idle)
    f.times[0] = (0, 100)
    p.step(250.0)
    s = p.summary()
    assert s["smt_steps"] == 4 and s["smt_migrations"] == 1
    assert s["smt_frac_idle"] == 0.5 and s["smt_frac_ours"] == 0.25 and s["smt_frac_foreign"] == 0.25
    assert s["smt_ms_idle"] == pytest.approx(225.0) and s["smt_ms_foreign"] == 500.0
    assert s["smt_sib_busy"] == pytest.approx((0.1 + 0.9 + 0.8 + 0.0) / 4)


def test_no_proc_gives_nothing():
    def nope(path):
        raise OSError(path)
    p = sp.SmtProbe(read=nope, task_stats=lambda: [])
    p.start()
    p.step(100.0)
    assert p.summary() == {}


def test_no_smt_sibling():
    f = Fake()
    p = sp.SmtProbe(read=lambda path: "3" if path.endswith("thread_siblings_list") else f.read(path),
                    task_stats=lambda: [])
    p.start()
    f.advance(50)
    p.step(100.0)
    s = p.summary()
    assert s["smt_frac_idle"] == 0 and math.isnan(s["smt_ms_idle"]) and math.isnan(s["smt_sib_busy"])


def test_pin_keeps_others_off_the_cpu_and_its_sibling():
    aff = {0: {0, 1, 20, 21}, 11: {0, 1, 20, 21}, 12: {0, 1, 20, 21}}
    topo = sp.Topology(read=lambda path: "1,21")
    pin = sp.DecodePin(1, True, topo=topo, setaffinity=lambda t, c: aff.__setitem__(t, set(c)),
                       getaffinity=lambda t: aff[t], tids=lambda: [11, 12])
    assert pin.install() == {1, 21}
    assert aff[11] == aff[12] == {0, 20}
    pin.enter()
    assert aff[0] == {1}
    pin.leave()
    assert aff[0] == {0, 1, 20, 21}


def test_pin_without_reserving_the_sibling_and_bad_cpu():
    aff = {0: {0, 1, 20, 21}, 11: set()}
    topo = sp.Topology(read=lambda path: "1,21")
    kw = dict(topo=topo, setaffinity=lambda t, c: aff.__setitem__(t, set(c)), getaffinity=lambda t: aff[t],
              tids=lambda: [11])
    assert sp.DecodePin(1, False, **kw).install() == {1}
    assert aff[11] == {0, 20, 21}
    with pytest.raises(ValueError):
        sp.DecodePin(5, False, **kw).install()


def test_pin_keeps_other_threads_off_keep_free():
    aff = {0: {0, 1, 2, 20, 21, 22}, 11: {0, 1, 2, 20, 21, 22}}
    topo = sp.Topology(read=lambda path: "1,21")
    pin = sp.DecodePin(1, True, topo=topo, setaffinity=lambda t, c: aff.__setitem__(t, set(c)),
                       getaffinity=lambda t: aff[t], tids=lambda: [11], keep_free=[2, 22])
    assert pin.install() == {1, 21}
    assert aff[11] == {0, 20}


def test_pin_outside_the_process_cpus():
    aff = {0: {0, 20}, 11: {0, 20}}           # the job's CORES leave CPU 1 and its sibling 21 out
    topo = sp.Topology(read=lambda path: "1,21")
    kw = dict(topo=topo, setaffinity=lambda t, c: aff.__setitem__(t, set(c)), getaffinity=lambda t: aff[t],
              tids=lambda: [11])
    with pytest.raises(ValueError):
        sp.DecodePin(1, True, **kw).install()
    pin = sp.DecodePin(1, True, allow_outside=True, **kw)
    assert pin.install() == {1, 21} and aff[11] == {0, 20}
    pin.enter()
    assert aff[0] == {1}
    pin.leave()
    assert aff[0] == {0, 20}


def test_check_pin_policy():
    topo = sp.Topology(read=lambda path: "9,29")
    ok = sp.check_pin_policy
    ok("static", 9, True, False, own={0, 9, 20, 29}, topo=topo)         # static: TACO never re-pins
    ok("tool_aware", None, False, False, own={9}, topo=topo)            # no --pin_decode
    ok("tool_aware", 9, True, True, own={0, 8, 20, 28}, topo=topo)      # ta_pin9_4: CORES 0-8,20-28
    ok("tool_aware", 9, False, True, own={0, 8, 20, 28, 29}, topo=topo)  # sibling not reserved
    for policy in ("tool_aware", "reactive"):
        with pytest.raises(ValueError, match="CPU 9,29 is in them"):      # normal CORES 0-9,20-29
            ok(policy, 9, True, True, own=set(range(10)) | set(range(20, 30)), topo=topo)
    with pytest.raises(ValueError, match="CPU 29 is in them"):
        ok("tool_aware", 9, True, True, own={0, 8, 20, 28, 29}, topo=topo)
    with pytest.raises(ValueError, match="--pin_outside"):             # CORES right, flag missing
        ok("tool_aware", 9, True, False, own={0, 8, 20, 28}, topo=topo)


def test_enter_with_sweep_moves_threads_born_since_install():
    aff = {0: {0, 1, 20, 21}, 11: {0, 1, 20, 21}}
    tids = [11]
    topo = sp.Topology(read=lambda path: "1,21")
    pin = sp.DecodePin(1, True, topo=topo, setaffinity=lambda t, c: aff.__setitem__(t, set(c)),
                       getaffinity=lambda t: aff[t], tids=lambda: tids)
    pin.install()
    aff[12] = {1}                     # born while the decoding thread was pinned: inherited CPU 1
    tids.append(12)
    pin.enter()                       # no sweep: it stays
    assert aff[12] == {1}
    pin.leave()
    pin.enter(sweep=True)
    assert aff[12] == {0, 20} and aff[0] == {1}


def test_sweep_new_moves_only_threads_born_since():
    aff = {0: {0, 1, 20, 21}, 11: {0, 1, 20, 21}}
    tids = [11]
    moved = []
    topo = sp.Topology(read=lambda path: "1,21")

    def setaff(t, c):
        moved.append(t)
        aff[t] = set(c)
    pin = sp.DecodePin(1, True, topo=topo, setaffinity=setaff, getaffinity=lambda t: aff[t], tids=lambda: tids)
    pin.install()
    moved.clear()
    assert pin.sweep_new(skip={0}) == 0 and moved == []      # nothing new: no syscall
    aff[13] = {1}
    tids.append(13)
    assert pin.sweep_new(skip={0}) == 1 and aff[13] == {0, 20}
    assert pin.sweep_new(skip={0}) == 0
