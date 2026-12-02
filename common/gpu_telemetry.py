#!/usr/bin/env python3
"""GPU telemetry beside a timed run: busy %, power (W), shader clock (GHz) and temperature (C) every 0.1 s, plus the active
fabric / memory / SoC clock levels and the CPU's Tctl when the driver exposes them.

Why: a package whose kernels were faster on every profiled and isolated timing decoded 7-9 % slower in the seeded agent bench
(Qwen3.8-27B kit, E351-E353). Device timers cannot see a lower clock under a power or thermal limit, nor host-bound idle; this
records both beside every A/B and bench run, so a "faster kernel, slower step" result shows its cause. The first half of a bench
after an idle gap decoded ~7 % faster than one run straight after other GPU work with the shader clock unchanged (E368): the
fabric clock sets memory bandwidth, so it is recorded too.

Card: the first /sys/class/drm/card*/device with gpu_busy_percent (connector entries such as card1-DP-1 have none); its first
hwmon gives power, clock and the edge temperature. Tctl: the hwmon named k10temp, if any.

CPU (user 11-24, E415): CPU and GPU share one DRAM system and the power budget, so CPU work beside a timed run slows it (a builder's
7-core python during a reference half, load 9.4). Each sample carries the 1-min load average, the whole machine's busy CPU and the
busy CPU of everything except --pid PID (the bench's own server, or a step script) and every process born under it while recording
(HRX-like E775: a harness step's own short-lived hsaco_run processes read as other CPU and other KFD clients), in % of one core
(top's convention: 250 = 2.5 cores busy). Descendants are found by ppid as new pids appear (only new pids' stat is read: a full
/proc scan costs ~12 ms); a process born and gone inside one 0.1 s sample is missed, its CPU then counted when its parent reaps it
(cutime).
A summary flags CONTAMINATED when that other CPU exceeds --cpu-max cores (default 2) in more than 10 % of the samples.
Who (HRX-like E965 / E967: two timing windows were lost to other CPU before the cause, another session's periodic `gcloud` / `gh`
starts, was found by hand; the flag named no process): while a sample's other CPU exceeds record's --cpu-max (default 2), the
recorder reads every process's utime + stime (one /proc scan, ~6 ms on ~660 processes; only in flagged samples, so a quiet run pays
nothing) and writes, for a sample with an earlier scan at most MAX_SCAN_GAP s before (its base), the top TOP_PROCS
processes by comm in % of one core into a 13th column ('gcloud:120,gh:30'; --pid's tree is not listed). The CONTAMINATED line then
names the top 3 over the flagged samples with their mean cores and share of the flagged other CPU, plus the unattributed share:
the first sample of each burst (no scan within MAX_SCAN_GAP), a process born and gone between two scans, and samples above the summary's
--cpu-max but below record's (a file recorded before 12-01 has no 13th column: 'processes unknown').

Other GPU clients (HRX-like E631: served dispatches ran 1.2-1.8x slow on some nights with memory-placement leads refuted, and busy %
cannot say whose work it was): the recorder snapshots, at start, every CLIENT_PERIOD s and on SIGTERM, every amdgpu DRM client's
cumulative engine time (/proc/PID/fdinfo/N: drm-engine-<engine> ns, one record per drm-pdev + drm-client-id however many fds or
processes hold it; only fds that link to /dev/dri/) and every KFD process (/sys/class/kfd/kfd/proc/PID), except --pid, into
OUT.clients.jsonl. KFD compute (loom-serve, HIP) shows in no engine counter: loom-serve holds a render node for its memory, but its
fdinfo shows DMA only. A process whose fd/ cannot be listed (another user's) is counted 'unreadable N', never skipped silently.
The summary's `gpu LABEL:` line, printed before the cpu line: other clients' engine time between the first and last snapshot (a
client new during the run from 0), as a share of that wall time; GPU-CONTAMINATED when the share exceeds --gpu-max % (default 1)
or another KFD process existed (its time cannot be measured); unknown without two snapshots (no .clients.jsonl: recorded before
11-26, or killed before its final snapshot). Engine time is time a client's jobs held a ring, an upper bound on interference.
Not seen: a GPU client (DRM or KFD) that opens and exits entirely between two snapshots (CLIENT_PERIOD, env GPU_TEL_CLIENT_PERIOD
for tests); graphics clients of root or another user are unreadable, counted in 'unreadable N' but not attributed, and the flag
does not refuse on them; a child of the server sharing its DRM client would read as another client (loom-serve does not fork today).

usage: gpu_telemetry.py [--root DIR] record OUT.tsv [--pid PID] [--cpu-max CORES]   runs until killed; one line per sample:
           t busy power_w clock_ghz temp_c fclk_mhz mclk_mhz socclk_mhz cpu_tctl_c load1 cpu_pct other_cpu_pct top_other
           (a column the machine does not expose is empty; the first sample's CPU columns are empty: they are deltas)
       gpu_telemetry.py [--root DIR] summary OUT.tsv [LABEL] [--cpu-max CORES] [--gpu-max PCT]   medians and p10 / p90 over the samples with
           busy >= 50 %, the busy share, and the CPU line (`cpu: unknown` for a file recorded without CPU columns); the clock
           with 3 decimals (the recorded 1 MHz: 2 decimals stepped 0.46 %, HRX-like E624; summaries before 11-26 have 2); with no
           busy sample it says 'no busy sample (max busy N %), no busy clock' and labels the all-sample medians (HRX-like E1033)
       gpu_telemetry.py [--root DIR] temp                       the edge temperature now, in whole C (a bench's thermal start gate)
--root: the directory that holds sys/ and proc/ (default /; a test points it at a fake tree). Exit 2 when no GPU card is found."""
import glob
import json
import os
import re
import signal
import statistics
import sys
import time


class NoGpu(Exception):
    pass


def card(root="/"):
    """the drm device directory of the first card with gpu_busy_percent"""
    hits = sorted(glob.glob(os.path.join(root, "sys/class/drm/card*/device/gpu_busy_percent")))
    if not hits:
        raise NoGpu(f"no {os.path.join(root, 'sys/class/drm/card*/device/gpu_busy_percent')}")
    return hits[0].rsplit("/", 1)[0]


def paths(root="/"):
    dev = card(root)
    hw = sorted(glob.glob(dev + "/hwmon/hwmon*"))
    if not hw:
        raise NoGpu(f"no hwmon under {dev}")
    hw = hw[0]
    return dev + "/gpu_busy_percent", hw + "/power1_average", hw + "/freq1_input", hw + "/temp1_input"


def extra_paths(root="/"):
    """the active fabric / memory / SoC clock tables and the CPU's Tctl (None when there is no k10temp hwmon)"""
    dev = card(root)
    tctl = None
    for h in sorted(glob.glob(os.path.join(root, "sys/class/hwmon/hwmon*"))):
        try:
            if open(h + "/name").read().strip() == "k10temp":
                tctl = h + "/temp1_input"
                break
        except OSError:
            continue
    return [dev + "/pp_dpm_fclk", dev + "/pp_dpm_mclk", dev + "/pp_dpm_socclk"], tctl


def active_mhz(p):
    """the level marked '*' in a pp_dpm_* table, in MHz (0 when none: a table caught mid-transition)"""
    for line in open(p):
        if line.rstrip().endswith("*"):
            return int(line.split(":")[1].strip().split("Mhz")[0])
    return 0


def read(p):
    with open(p) as f:
        return int(f.read().strip())


def opt(f, p):
    """f(p) as text, '' when the file is missing or unreadable"""
    try:
        return str(f(p))
    except (OSError, ValueError, IndexError):
        return ""


def ppid_of(root, p):
    st = open(os.path.join(root, f"proc/{p}/stat")).read()
    return int(st[st.rindex(")") + 2:].split()[1])


class Tree:
    """PID and every process born under it since recording started; members stay members after they exit (a KFD entry can
    outlive its /proc entry). Only pids not seen before are read, in ascending order so a parent is classified first."""
    def __init__(self, root, pid):
        self.root, self.members, self.known = root, {int(pid)}, {int(pid)}

    def update(self):
        try:
            new = sorted(int(x) for x in os.listdir(os.path.join(self.root, "proc")) if x.isdigit() and int(x) not in self.known)
        except OSError:
            return self.members
        for p in new:
            try:
                if ppid_of(self.root, p) in self.members:
                    self.members.add(p)
            except (OSError, ValueError, IndexError):
                continue   # gone before it was read: unknown, retried next time
            self.known.add(p)
        return self.members


def cpu_counters(root="/", pid=None):
    """(wall s, busy jiffies, total jiffies, cpus, own jiffies or None) from /proc; pid: one PID or a Tree (own = utime + stime
    + cutime + cstime summed over its live members: a reaped member's time moves into its parent's cutime, never counted twice)"""
    with open(os.path.join(root, "proc/stat")) as f:
        lines = f.read().split("\n")
    v = [int(x) for x in lines[0].split()[1:]]
    cpus = sum(1 for l in lines if l.startswith("cpu") and l[3:4].isdigit())
    idle = v[3] + (v[4] if len(v) > 4 else 0)
    own = None
    if isinstance(pid, Tree):
        own, alive = 0, 0
        for p in pid.update():
            try:
                st = open(os.path.join(root, f"proc/{p}/stat")).read()
            except OSError:
                continue   # exited
            fs = st[st.rindex(")") + 2:].split()
            own += int(fs[11]) + int(fs[12]) + int(fs[13]) + int(fs[14])   # utime, stime, cutime, cstime (stat fields 14-17)
            alive += 1
        own = own if alive else None
    elif pid:
        try:
            st = open(os.path.join(root, f"proc/{pid}/stat")).read()
            fs = st[st.rindex(")") + 2:].split()   # fields after the command name (which may hold spaces)
            own = int(fs[11]) + int(fs[12])         # utime, stime (stat fields 14, 15)
        except (OSError, ValueError, IndexError):
            own = None
    return time.time(), sum(v) - idle, sum(v), cpus, own


def cpu_columns(prev, cur, tck=100):
    """(cpu_pct, other_cpu_pct) between two cpu_counters() readings, in % of one core; other = minus the PID's own CPU"""
    dt, dbusy, dtot = cur[0] - prev[0], cur[1] - prev[1], cur[2] - prev[2]
    if dtot <= 0 or dt <= 0:
        return "", ""
    pct = 100.0 * cur[3] * dbusy / dtot
    other = pct
    if prev[4] is not None and cur[4] is not None:
        other = max(0.0, pct - 100.0 * (cur[4] - prev[4]) / tck / dt)
    return f"{pct:.0f}", f"{other:.0f}"


TOP_PROCS = 5        # processes per scanned sample in the top_other column (bounded output)
MAX_SCAN_GAP = 0.5   # s: a scan older than this is no baseline (the gap's processes would be mixed into one sample)


def proc_ticks(root="/", exclude=None):
    """(time, {pid: (comm, utime + stime)}) of every process but exclude's (a Tree or a pid); a process gone mid-scan is skipped"""
    proc = os.path.join(root, "proc")
    ex = exclude.members if isinstance(exclude, Tree) else {int(exclude)} if exclude else set()
    out = {}
    for x in os.listdir(proc):
        if not x.isdigit() or int(x) in ex:
            continue
        try:
            st = open(f"{proc}/{x}/stat").read()
            fs = st[st.rindex(")") + 2:].split()
            out[int(x)] = (st[st.index("(") + 1:st.rindex(")")], int(fs[11]) + int(fs[12]))
        except (OSError, ValueError, IndexError):
            continue
    return time.time(), out


def proc_top(prev, cur, tck=100, n=TOP_PROCS):
    """the top_other column between two proc_ticks() scans: 'comm:pct,...' (% of one core, summed by comm, highest first);
    '' without a baseline (none, or older than MAX_SCAN_GAP). A pid new since prev counts from 0 (born inside the interval)."""
    if prev is None or not 0 < cur[0] - prev[0] <= MAX_SCAN_GAP:
        return ""
    dt, by = cur[0] - prev[0], {}
    for p, (comm, ticks) in cur[1].items():
        d = ticks - prev[1].get(p, (comm, 0))[1]
        if d > 0:
            c = re.sub(r"[^\w.+-]", "_", comm) or "?"   # the column's separators (',' ':' tab) never come from a comm
            by[c] = by.get(c, 0) + 100.0 * d / tck / dt
    return ",".join(f"{c}:{v:.0f}" for c, v in sorted(by.items(), key=lambda kv: -kv[1])[:n])


def sample(busy, power, freq, temp, clocks, tctl, cpu=("", "", "")):
    ex = "\t".join(opt(active_mhz, c) for c in clocks) + "\t" + (opt(lambda p: f"{read(p) / 1e3:.0f}", tctl) if tctl else "")
    return (f"{time.time():.2f}\t{read(busy)}\t{read(power) / 1e6:.1f}\t{read(freq) / 1e9:.3f}\t{read(temp) / 1e3:.0f}\t{ex}\t"
            + "\t".join(cpu) + "\n")


CLIENT_PERIOD = 5.0   # s between client snapshots: a scan of ~820 processes took 14 ms (0.3 % of one core at 5 s), and a client that
                      # exits mid-run loses at most its last 5 s


def clients_path(tsv):
    return (tsv[:-4] if tsv.endswith(".tsv") else tsv) + ".clients.jsonl"


ENGINE = re.compile(r"drm-engine-(?!capacity-)([\w-]+):\s*(\d+) ns")


def gpu_clients(root="/", exclude=None):
    """one snapshot: {"t", "clients": {pdev/client-id: {pid, comm, ns: {engine: ns}}}, "kfd": {pid: comm}, "unreadable": N}.
    A client held by several processes belongs to the lowest pid; amdgpu fdinfo without a client id is keyed by its pid/fd
    (counted, never merged); an engine line that does not parse makes the snapshot an error (the summary says unknown)."""
    proc = os.path.join(root, "proc")
    comm = lambda p: (opt(lambda q: open(q).read().strip(), f"{proc}/{p}/comm") or "?")
    clients, unreadable = {}, 0
    ex = {str(x) for x in (exclude.update() if isinstance(exclude, Tree) else [exclude] if exclude else [])}
    for p in sorted((x for x in os.listdir(proc) if x.isdigit()), key=int):
        if p in ex:
            continue
        try:
            fds = os.listdir(f"{proc}/{p}/fd")
        except PermissionError:
            unreadable += 1
            continue
        except OSError:   # exited
            continue
        for fd in fds:
            try:
                if not os.readlink(f"{proc}/{p}/fd/{fd}").startswith("/dev/dri/"):
                    continue
                txt = open(f"{proc}/{p}/fdinfo/{fd}").read()
            except PermissionError:
                unreadable += 1
                break
            except OSError:
                continue
            kv = dict(l.split(":", 1) for l in txt.splitlines() if ":" in l)
            if kv.get("drm-driver", "").strip() != "amdgpu":
                continue
            eng = [l for l in txt.splitlines() if l.startswith("drm-engine-") and not l.startswith("drm-engine-capacity-")]
            ns = {m.group(1): int(m.group(2)) for m in map(ENGINE.fullmatch, (l.strip() for l in eng)) if m}
            if len(ns) != len(eng):
                raise ValueError(f"unparsed engine line in {proc}/{p}/fdinfo/{fd}: {eng}")
            cid = kv.get("drm-client-id", "").strip()
            key = f"{kv.get('drm-pdev', '').strip()}/{cid}" if cid else f"pid{p}/fd{fd}"
            clients.setdefault(key, {"pid": int(p), "comm": comm(p), "ns": ns})
    kd = os.path.join(root, "sys/class/kfd/kfd/proc")
    kfd = {p: comm(p) for p in (sorted(os.listdir(kd)) if os.path.isdir(kd) else []) if p.isdigit() and p not in ex}
    return {"t": round(time.time(), 3), "clients": clients, "kfd": kfd, "unreadable": unreadable}


def snapshot(f, root, pid):
    """one JSON line; an error is recorded as such (the summary then says unknown), never dropped"""
    try:
        d = gpu_clients(root, pid)
    except (OSError, ValueError) as e:
        d = {"t": round(time.time(), 3), "error": str(e)[:300]}
    f.write(json.dumps(d, sort_keys=True) + "\n")


def record(out, root="/", period=0.1, pid=None, cpu_max=2.0):
    busy, power, freq, temp = paths(root)
    clocks, tctl = extra_paths(root)
    tck = os.sysconf("SC_CLK_TCK")
    prev, scan = None, None
    pid = Tree(root, pid) if pid else None
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))   # the callers' `kill $TEL`: leave through the final client snapshot
    with open(out, "w", buffering=1) as f, open(clients_path(out), "w", buffering=1) as cf:
        snapshot(cf, root, pid)
        last, every = time.time(), float(os.environ.get("GPU_TEL_CLIENT_PERIOD", CLIENT_PERIOD))   # env: tests cross the period
        try:
            while True:
                if time.time() - last >= every:
                    snapshot(cf, root, pid)
                    last = time.time()
                try:
                    cur = cpu_counters(root, pid)
                    load = open(os.path.join(root, "proc/loadavg")).read().split()[0]
                    cpu = (load,) + (cpu_columns(prev, cur, tck) if prev else ("", ""))
                    prev = cur
                except (OSError, ValueError, IndexError):
                    cpu = ("", "", "")
                top = ""
                if cpu[2] and float(cpu[2]) > 100.0 * cpu_max:   # flagged: who (one scan; the last flagged sample's is the base)
                    try:
                        new = proc_ticks(root, pid)
                        top, scan = proc_top(scan, new, tck), new
                    except OSError:
                        scan = None
                cpu = cpu + (top,)
                try:
                    f.write(sample(busy, power, freq, temp, clocks, tctl, cpu))
                except OSError:
                    pass
                time.sleep(period)
        finally:
            snapshot(cf, root, pid)


CONTAMINATED_SHARE = 0.10   # share of samples above --cpu-max that flags a run


def samples(path):
    """(all rows, rows with busy >= 50 %) of a recorded tsv"""
    rows = [l.rstrip("\n").split("\t") for l in open(path) if l.count("\t") >= 4]
    return rows, [r for r in rows if int(r[1]) >= 50]


def busy_values(rows, i):
    """column i over ROWS (the summary passes the busy samples, or all samples on its explicit no-busy line)"""
    xs = [float(r[i]) for r in rows]
    if i >= 5:   # a pp_dpm_* table caught mid-transition shows no active level (0): not a clock (E371)
        xs = [x for x in xs if x > 0] or [0.0]
    return xs


def busy_clock(path):
    """the median shader clock while busy (GHz) at the recorded 1 MHz resolution, or None without a busy sample
    (events_summary's cycles table: HRX-like E624, tel.txt's 2-decimal clock stepped 0.46 % against a 0.27 % lane floor).
    None, never the all-sample median, when no sample reached busy >= 50 %: that median is idle clock (HRX-like E1033)."""
    _, busy = samples(path)
    return statistics.median(busy_values(busy, 3)) if busy else None


def summary(path, label="", cpu_max=2.0, gpu_max=1.0):
    rows, busy = samples(path)
    if not rows:
        print(f"  telemetry {label}: no samples")
        return 1
    q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(f * len(xs)))]

    # no busy sample (HRX-like E1033: a 2 %-duty counter stage read 'while busy ... clock 0.917' from the all-sample median, idle
    # clock): say so and print no busy clock; the all-sample medians follow under another name ('sclk', not 'clock N') so the
    # parsers of 'while busy: ... clock N' (events_summary, agent_ab_summary) find no clock and refuse, never read idle as busy
    src = busy or rows

    def col(i, d=2):
        xs = busy_values(src, i)
        return f"{statistics.median(xs):.{d}f} (p10 {q(xs, 0.1):.{d}f}, p90 {q(xs, 0.9):.{d}f})"
    more = ""
    if all(len(r) >= 9 and r[5] for r in rows):
        more = f"; fclk {col(5)} MHz, mclk {col(6)} MHz, socclk {col(7)} MHz"
        if all(r[8] for r in rows):
            more += f", cpu {col(8)} C"
    head = f"  telemetry {label}: {len(rows)} samples, busy >= 50 % in {len(busy) / len(rows):.0%}; "
    if busy:
        print(head + f"while busy: power {col(2)} W, clock {col(3, 3)} GHz, temp {col(4)} C" + more)
    else:
        print(head + f"while busy: no busy sample (max busy {max(int(r[1]) for r in rows)} %), no busy clock; all samples, idle "
              f"included: power {col(2)} W, sclk {col(3, 3)} GHz, temp {col(4)} C" + more)
    print(gpu_line(clients_path(path), label, gpu_max))
    print(cpu_line(rows, label, cpu_max))
    return 0


def gpu_line(cpath, label, gpu_max):
    """the other-GPU-clients line: engine time of every client but the server between the first and last snapshot, per process,
    and the flag (unknown without two good snapshots: no record, an error snapshot, or a recorder killed before its final one)"""
    try:
        snaps = [json.loads(l) for l in open(cpath)]
    except FileNotFoundError:
        return f"  gpu {label}: unknown (no GPU client record {os.path.basename(cpath)})"
    except (OSError, ValueError) as e:
        return f"  gpu {label}: unknown (unreadable GPU client record: {e})"
    bad = [s.get("error", "no clients") for s in snaps if "clients" not in s]
    if bad:
        return f"  gpu {label}: unknown (a client snapshot failed: {bad[0]})"
    wall = snaps[-1]["t"] - snaps[0]["t"] if len(snaps) >= 2 else 0
    if wall <= 0:
        return f"  gpu {label}: unknown ({len(snaps)} client snapshot(s): no start and end)"
    first, seen = snaps[0]["clients"], {}
    for s in snaps:
        seen.update(s["clients"])   # a client's last-seen counters (one that exited counts up to its last snapshot)
    per = {}
    for key, c in seen.items():
        base = first.get(key, {}).get("ns", {})
        for eng, ns in c["ns"].items():
            d = ns - base.get(eng, 0)
            if d > 0:
                who = per.setdefault((c["comm"], c["pid"]), {})
                who[eng] = who.get(eng, 0) + d
    tot = {w: sum(e.values()) for w, e in per.items()}
    total = sum(tot.values())
    kfd = {}
    for s in snaps:
        kfd.update(s["kfd"])
    share = 100.0 * total / 1e9 / wall
    top = sorted(tot, key=lambda w: -tot[w])
    who = ", ".join(f"{c} {p} {tot[(c, p)] / 1e6:.1f} ms (" + ", ".join(f"{e} {v / 1e6:.1f}" for e, v in sorted(per[(c, p)].items()))
                    + ")" for c, p in top[:5]) or "none"
    unread = max(s["unreadable"] for s in snaps)
    body = (f"other GPU clients {total / 1e6:.1f} ms engine time in {wall:.1f} s ({share:.2f} % of wall, flag above {gpu_max:g} %): "
            f"{who}; other KFD processes {', '.join(f'{c} {p}' for p, c in sorted(kfd.items())) or 'none'}; {len(snaps)} snapshots; "
            f"unreadable {unread} processes (another user's: not counted)")
    over = [f"{c} {p} {tot[(c, p)] / 1e6:.1f} ms" for c, p in top[:3]] if share > gpu_max else []
    over += [f"kfd {c} {p} unmeasured" for p, c in sorted(kfd.items())]
    return f"  gpu {label}: " + (f"GPU-CONTAMINATED ({', '.join(over)}): " if over else "clean: ") + body


def cpu_line(rows, label, cpu_max):
    """the CPU line: other CPU (all but the bench's server) in cores, and the CONTAMINATED flag (unknown without CPU columns)"""
    oth = [float(r[11]) / 100 for r in rows if len(r) >= 12 and r[11]]
    load = [float(r[9]) for r in rows if len(r) >= 12 and r[9]] or [0.0]
    if not oth:
        return f"  cpu {label}: unknown (no CPU columns)"
    q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(f * len(xs)))]
    share = sum(1 for x in oth if x > cpu_max) / len(oth)
    flag = "CONTAMINATED" if share > CONTAMINATED_SHARE else "clean"
    return (f"  cpu {label}: {flag}: other CPU (beside the server) median {statistics.median(oth):.2f} cores (p90 {q(oth, 0.9):.2f}), "
            f"> {cpu_max:g} cores in {share:.0%} of samples (flag above {CONTAMINATED_SHARE:.0%}); load1 median "
            f"{statistics.median(load):.2f} (max {max(load):.2f})" + (who_line(rows, cpu_max) if flag == "CONTAMINATED" else ""))


def who_line(rows, cpu_max, n=3):
    """'; top other CPU in flagged samples: comm C cores (S %), ...; unattributed U %' over the samples above cpu_max (the
    top_other column; a file without it: 'processes unknown')"""
    flagged = [r for r in rows if len(r) >= 12 and r[11] and float(r[11]) > 100.0 * cpu_max]
    if not any(len(r) >= 13 for r in rows):
        return "; processes unknown (recorded without the top_other column)"
    total, by = sum(float(r[11]) for r in flagged), {}
    for r in flagged:
        for item in (r[12].split(",") if len(r) >= 13 and r[12] else []):
            c, v = item.rsplit(":", 1)
            by[c] = by.get(c, 0.0) + float(v)
    top = sorted(by.items(), key=lambda kv: -kv[1])[:n]
    named = ", ".join(f"{c} {v / 100 / len(flagged):.2f} cores ({v / total:.0%})" for c, v in top) or "none"
    return f"; top other CPU in flagged samples: {named}; unattributed {max(0.0, 1 - sum(by.values()) / total):.0%}"


def main(argv):
    root, pid, cpu_max, gpu_max = "/", None, 2.0, 1.0
    argv = list(argv)
    for flag in ("--root", "--pid", "--cpu-max", "--gpu-max"):
        if flag in argv:
            i = argv.index(flag)
            if i + 1 >= len(argv):
                print(f"gpu_telemetry: {flag} needs a value", file=sys.stderr)
                return 2
            v = argv[i + 1]
            del argv[i:i + 2]
            if flag == "--root":
                root = v
            elif flag == "--pid":
                pid = int(v) if v.isdigit() else None   # no server pid found: other CPU = all CPU (stricter)
            elif flag == "--cpu-max":
                cpu_max = float(v)
            else:
                gpu_max = float(v)
    try:
        if len(argv) >= 2 and argv[0] == "record":
            record(argv[1], root, pid=pid, cpu_max=cpu_max)
        elif len(argv) >= 2 and argv[0] == "summary":
            return summary(argv[1], argv[2] if len(argv) > 2 else "", cpu_max, gpu_max)
        elif argv[:1] == ["temp"]:
            print(round(read(paths(root)[3]) / 1e3))
            return 0
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except NoGpu as e:
        print(f"gpu_telemetry: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
