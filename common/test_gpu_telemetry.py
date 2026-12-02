#!/usr/bin/env python3
"""Tests of gpu_telemetry.py on a fake sysfs tree (--root). Each case names the recurrence it prevents.
usage: python3 test_gpu_telemetry.py (exit 1 on a failure)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "gpu_telemetry.py")
fails = []


def case(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


def put(root, rel, text):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(text)


def fake_sysfs(root, fclk_active=True, k10temp=True):
    # a connector entry sorts before the GPU and has a device/ without gpu_busy_percent (card1-DP-1 on a real machine)
    os.makedirs(os.path.join(root, "sys/class/drm/card0-DP-1/device/hwmon/hwmon9"), exist_ok=True)
    put(root, "sys/class/drm/card0-DP-1/device/hwmon/hwmon9/temp1_input", "99000\n")
    d = "sys/class/drm/card1/device"
    put(root, d + "/gpu_busy_percent", "100\n")
    put(root, d + "/hwmon/hwmon6/power1_average", "85000000\n")
    put(root, d + "/hwmon/hwmon6/freq1_input", "2150000000\n")
    put(root, d + "/hwmon/hwmon6/temp1_input", "54000\n")
    put(root, d + "/pp_dpm_fclk", "0: 800Mhz\n1: 1600Mhz" + (" *" if fclk_active else "") + "\n")
    put(root, d + "/pp_dpm_mclk", "0: 1000Mhz\n1: 4000Mhz *\n")
    put(root, d + "/pp_dpm_socclk", "0: 400Mhz *\n1: 1200Mhz\n")
    put(root, "sys/class/hwmon/hwmon0/name", "acpitz\n")
    put(root, "sys/class/hwmon/hwmon0/temp1_input", "30000\n")
    if k10temp:
        put(root, "sys/class/hwmon/hwmon3/name", "k10temp\n")
        put(root, "sys/class/hwmon/hwmon3/temp1_input", "71000\n")
    os.makedirs(os.path.join(root, "sys/class/hwmon/hwmon5"), exist_ok=True)   # a hwmon without a name file (seen on some drivers)
    put(root, "proc/stat", "cpu  100 0 100 800 0 0 0 0 0 0\ncpu0 50 0 50 400 0 0 0 0 0 0\ncpu1 50 0 50 400 0 0 0 0 0 0\nintr 1\n")
    put(root, "proc/loadavg", "9.40 3.31 4.37 2/1904 3302311\n")


def run(*args):
    p = subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def recorded(root, seconds=0.45):
    out = os.path.join(root, "tel.tsv")
    p = subprocess.Popen([sys.executable, TOOL, "--root", root, "record", out])
    time.sleep(seconds)
    p.kill(); p.wait()
    return out, [l.rstrip("\n").split("\t") for l in open(out)]


with tempfile.TemporaryDirectory() as root:
    fake_sysfs(root)
    # the thermal start gate must read the GPU's edge sensor, not a connector's or the first hwmon in the system
    rc, out, _ = run("--root", root, "temp")
    case("temp: the card with gpu_busy_percent, its hwmon edge sensor (54 C, not the connector's 99)", rc == 0 and out.strip() == "54")
    # the columns agent_ab.sh and the summary read: t busy power clock temp fclk mclk socclk tctl
    tsv, rows = recorded(root)
    case("record: samples written while running (killed like agent_ab kills it)", len(rows) >= 2)
    r = rows[0]
    case("record: busy / power W / clock GHz / temp C scaled from sysfs units", r[1:5] == ["100", "85.0", "2.150", "54"])
    case("record: active fclk / mclk / socclk level and the k10temp Tctl (E368: the fabric clock, not the shader clock, moved)",
         r[5:9] == ["1600", "4000", "400", "71"])
    rc, out, _ = run("--root", root, "summary", tsv, "h1-pkg")
    case("summary: one line with the busy share and every column's median", rc == 0 and "telemetry h1-pkg:" in out
         and "busy >= 50 % in 100%" in out and "power 85.00" in out and "fclk 1600.00" in out and "cpu 71.00" in out)

with tempfile.TemporaryDirectory() as root:
    # HRX-like E624: the summary printed the shader clock with 2 decimals (2.18 / 2.19 GHz: 0.46 % steps) while the cycles table it
    # feeds is compared with a 0.27 % lane floor; a 0.2 % clock difference (2.180 vs 2.184) must survive the summary
    outs = []
    for ghz in ("2.180", "2.184"):
        p = os.path.join(root, ghz + ".tsv")
        open(p, "w").write("".join(f"{1000 + i:.2f}\t100\t85.0\t{ghz}\t80\t1600\t1000\t1104\t80\t0.5\t900\t0\n" for i in range(9)))
        outs.append(run("summary", p, "x")[1])
    case("summary: the busy clock at the recorded 1 MHz (3 decimals), not 2", "clock 2.180 (p10 2.180" in outs[0]
         and "clock 2.184 (p10 2.184" in outs[1])

with tempfile.TemporaryDirectory() as root:
    # HRX-like E1033: a counter stage at ~2 % GPU duty (q565, 12-02) had no sample at busy >= 50 %, and the summary printed the
    # all-sample median as 'while busy: ... clock 0.917', idle clock read as a busy clock. With no busy sample: no busy clock from
    # the summary line, busy_clock(), or events_summary's cycles clock (tel.tsv first, then the tel.txt regex); a run with one busy
    # sample keeps its busy clock (control)
    sys.path.insert(0, HERE)
    import gpu_telemetry as gt0
    import events_summary
    for name, busy_at in (("idle", None), ("onebusy", 4)):
        d = os.path.join(root, name)
        os.makedirs(d)
        tsv = os.path.join(d, "tel.tsv")
        rows = [(1000 + i * 0.1, 26 if i == 3 else (60 if i == busy_at else 5), 2.500 if i == busy_at else 0.700 + 0.01 * i)
                for i in range(9)]
        open(tsv, "w").write("".join(f"{t:.2f}\t{b}\t31.1\t{c:.3f}\t61\t1850\t1000\t736\t76\t1.3\t100\t0\n" for t, b, c in rows))
        out = run("summary", tsv, name)[1]
        open(os.path.join(d, "tel.txt"), "w").write(out)
        if busy_at is None:
            case("no busy sample: the summary says so with the max busy and gives no busy clock",
                 "while busy: no busy sample (max busy 26 %), no busy clock; all samples, idle included:" in out
                 and "clock 0." not in out)
            case("no busy sample: busy_clock() is None (not the all-sample median)", gt0.busy_clock(tsv) is None)
            os.remove(tsv)   # events_summary then reads tel.txt's 'while busy: ... clock N': it must find none
            case("no busy sample: events_summary's cycles clock is missing from tel.tsv and from tel.txt",
                 events_summary.busy_clock(d) == (None, None))
        else:
            case("one busy sample (control): its clock is the busy clock in the summary and busy_clock()",
                 "while busy: power 31.10" in out and "clock 2.500 (p10 2.500" in out and gt0.busy_clock(tsv) == 2.5)

with tempfile.TemporaryDirectory() as root:
    # E371: a pp_dpm table caught mid-transition has no '*' level; a 0 clock must not drag the p10 to 0
    fake_sysfs(root, fclk_active=False)
    tsv, rows = recorded(root)
    case("record: a table with no active level records 0", rows and rows[0][5] == "0")
    with open(tsv, "a") as f:
        f.write("\t".join([rows[0][0], "100", "85.0", "2.150", "54", "1600", "4000", "400", "71"]) + "\n")
    rc, out, _ = run("summary", tsv)
    case("summary: 0 (no active level) is dropped from the clock column, not counted", "fclk 1600.00 (p10 1600.00" in out)

with tempfile.TemporaryDirectory() as root:
    # a machine without the k10temp driver still records the GPU columns
    fake_sysfs(root, k10temp=False)
    tsv, rows = recorded(root)
    case("record without k10temp: GPU columns and clocks, Tctl empty, CPU columns still at 9-11 (fixed positions)",
         rows and rows[0][1:8] == ["100", "85.0", "2.150", "54", "1600", "4000", "400"] and rows[0][8] == "" and len(rows[0]) == 13
         and rows[0][9] == "9.40")
    rc, out, _ = run("summary", tsv)
    case("summary without Tctl: clocks shown, no 'cpu .. C' part", rc == 0 and "fclk 1600.00" in out and " C\n" not in out.split("fclk")[1].split("\n")[0] + "\n")

with tempfile.TemporaryDirectory() as root:
    # no GPU: a clear refusal (exit 2), never a traceback a bench mistakes for a crash in its own code
    os.makedirs(os.path.join(root, "sys/class/drm"))
    rc, _, err = run("--root", root, "temp")
    case("no card: exit 2 with a message", rc == 2 and "no " in err and "Traceback" not in err)
    rc, _, err = run("--root", root, "record", os.path.join(root, "x.tsv"))
    case("no card, record: exit 2 at once (a bench's telemetry must not silently record nothing)", rc == 2)
    empty = os.path.join(root, "empty.tsv")
    open(empty, "w").close()
    rc, out, _ = run("summary", empty, "h2")
    case("summary of no samples: says so, exit 1", rc == 1 and "no samples" in out)

# CPU beside the bench (E415): a builder's 7-core python during a reference half. The columns are deltas of /proc/stat; the
# server's own CPU (/proc/PID/stat utime + stime) is subtracted so the flag measures other work only.
sys.path.insert(0, HERE)
import gpu_telemetry as gt  # noqa: E402
prev = (0.0, 0, 1000, 32, 0)
cur = (1.0, 250, 2000, 32, 300)    # 25 % of 32 CPUs busy = 8 cores; the server used 300 jiffies at 100/s = 3 cores
case("cpu_columns: busy in % of one core, other = minus the server's own", gt.cpu_columns(prev, cur, 100) == ("800", "500"))
case("cpu_columns: no server reading = other is all CPU (stricter, never laxer)", gt.cpu_columns(prev[:4] + (None,), cur, 100) == ("800", "800"))
case("cpu_columns: no time passed = empty, not a division by zero", gt.cpu_columns(prev, prev, 100) == ("", ""))


def tsv_rows(path, others, base="1.0\t100\t85.0\t2.150\t90\t1600\t4000\t400\t70\t3.0\t"):
    with open(path, "w") as f:
        for o in others:
            f.write(base + f"{o + 100}\t{o}\n")


with tempfile.TemporaryDirectory() as root:
    t = os.path.join(root, "t.tsv")
    tsv_rows(t, [50] * 85 + [400] * 15)      # 15 % of samples above 2 cores of other CPU
    rc, out, _ = run("summary", t, "h1-ref")
    case("summary: other CPU > 2 cores in 15 % of samples -> CONTAMINATED", rc == 0 and "cpu h1-ref: CONTAMINATED" in out)
    tsv_rows(t, [50] * 95 + [400] * 5)       # a 5 % blip (a cron job) is below the 10 % share
    rc, out, _ = run("summary", t, "h1-ref")
    case("summary: a 5 % blip stays clean", "cpu h1-ref: clean" in out)
    rc, out, _ = run("summary", t, "h1-ref", "--cpu-max", "0.4")
    case("summary: --cpu-max sets the core threshold", "CONTAMINATED" in out and "> 0.4 cores" in out)
    with open(t, "w") as f:                  # a file recorded before the CPU columns existed (11-23 benches)
        f.write("1.0\t100\t85.0\t2.150\t90\t1600\t4000\t400\t70\n")
    rc, out, _ = run("summary", t, "old")
    case("summary of an old file: GPU line as before, CPU unknown (never 'clean')", rc == 0 and "cpu old: unknown" in out
         and "fclk 1600.00" in out)
    fake_sysfs(root)
    p = subprocess.Popen([sys.executable, TOOL, "--root", root, "record", t, "--pid", "4242"])
    time.sleep(0.25)
    put(root, "proc/stat", "cpu  500 0 100 1200 0 0 0 0 0 0\ncpu0 1 0 0 0\ncpu1 1 0 0 0\n")   # 400 busy of 800 jiffies on 2 CPUs
    time.sleep(0.25)
    p.kill(); p.wait()
    rows = [l.rstrip("\n").split("\t") for l in open(t)]
    case("record: first sample's CPU columns empty, a later one shows the /proc/stat delta (1 core = 100 %)",
         rows[0][10:12] == ["", ""] and ["100", "100"] in [r[10:12] for r in rows])

# The step's own processes are not 'other' (HRX-like E775: q255's harness, a run of short hsaco_run processes started by the step
# script, read CPU-CONTAMINATED (p90 27.8 cores) and GPU-CONTAMINATED (its last hsaco_run's KFD entry, pid gone by the final
# snapshot) with no third client). --pid PID excludes PID and every process born under it while recording, also after it exits.
def stat(pid, comm, ppid, utime=0, cutime=0):
    return f"{pid} ({comm}) S {ppid} {pid} {pid} 0 -1 0 0 0 0 0 {utime} 0 {cutime} 0 20 0 1 0 0 0 0\n"


def own_tree_run(root, ppid):
    """record --pid 4242; a child (parent ppid) appears, burns all the busy CPU, opens KFD and exits before the end"""
    fake_sysfs(root)
    put(root, "proc/4242/stat", stat(4242, "bash", 1))
    out = os.path.join(root, "o.tel.tsv")
    p = subprocess.Popen([sys.executable, TOOL, "--root", root, "record", out, "--pid", "4242"], env=dict(os.environ, GPU_TEL_CLIENT_PERIOD="0.2"))
    time.sleep(0.3)
    put(root, "proc/4243/stat", stat(4243, "hsaco_run", ppid))
    os.makedirs(os.path.join(root, "sys/class/kfd/kfd/proc/4243"))
    time.sleep(0.3)
    put(root, "proc/stat", "cpu  500 0 100 1200 0 0 0 0 0 0\ncpu0 1 0 0 0\ncpu1 1 0 0 0\n")   # 1 core busy
    put(root, "proc/4243/stat", stat(4243, "hsaco_run", ppid, utime=1000))
    time.sleep(0.3)
    shutil.rmtree(os.path.join(root, "proc/4243"))                       # exited; its KFD entry lingers (as on 11-28)
    time.sleep(0.3)
    p.terminate(); p.wait()
    rows = [l.rstrip("\n").split("\t") for l in open(out)]
    return rows, run("summary", out, "h")[1]


with tempfile.TemporaryDirectory() as root:
    rows, out = own_tree_run(root, 4242)
    case("own tree: a child of --pid burning the CPU is not other CPU", ["100", "0"] in [r[10:12] for r in rows]
         and ["100", "100"] not in [r[10:12] for r in rows])
    case("own tree: a child of --pid that exited is not another KFD client", "  gpu h: clean" in out)
with tempfile.TemporaryDirectory() as root:
    rows, out = own_tree_run(root, 1)                                   # control: the same process, not under --pid
    case("own tree control: an unrelated process is other CPU and a KFD client", ["100", "100"] in [r[10:12] for r in rows]
         and "GPU-CONTAMINATED" in out)

# Who the other CPU was (HRX-like E965 / E967: q340 read CPU-CONTAMINATED in two windows on a machine where nothing was built or
# tested; the cause, another session's `gcloud cloud-shell ssh` and `gh` pollers starting every 30-120 s, was found by asking that
# session, E968; the CONTAMINATED line named no process). Flagged samples carry the top processes (13th column, % of one core by
# comm); the CONTAMINATED line names the top 3 over the flagged samples only.
def who_tsv(path, named_first=True):
    """85 quiet samples (cron at 0.45 cores, below the flag) + 15 flagged at 4 cores: gcloud 3, gh 0.6, bash 0.2 cores; the first
    flagged sample has no column (the first of a burst has no earlier scan)"""
    base = "1.0\t100\t85.0\t2.150\t90\t1600\t4000\t400\t70\t3.0\t"
    with open(path, "w") as f:
        for _ in range(85):
            f.write(base + "150\t50\tcron:45\n")
        for i in range(15):
            f.write(base + "500\t400\t" + ("" if i == 0 else "gcloud:300,gh:60,bash:20") + "\n")


with tempfile.TemporaryDirectory() as root:
    t = os.path.join(root, "w.tsv")
    who_tsv(t)
    rc, out, _ = run("summary", t, "q340")
    line = ([l for l in out.splitlines() if l.startswith("  cpu q340: ")] or [""])[0]
    case("who: CONTAMINATED names the top processes over the flagged samples, mean cores and share of the flagged other CPU",
         line.startswith("  cpu q340: CONTAMINATED") and "top other CPU in flagged samples: gcloud 2.80 cores (70%), "
         "gh 0.56 cores (14%), bash 0.19 cores (5%)" in line)
    case("who: a process busy only in clean samples is not named (cron at 0.45 cores below the flag)", "cron" not in line)
    case("who: the flagged other CPU no scan attributed is reported (first sample of a burst)", "unattributed 11%" in line)
    rc, out, _ = run("summary", t, "q340", "--cpu-max", "5")
    case("who: a clean line names nobody (bounded output)", "  cpu q340: clean" in out and "gcloud" not in out)
    tsv_rows(t, [50] * 85 + [400] * 15)      # recorded before the column existed (12 columns)
    rc, out, _ = run("summary", t, "old")
    case("who: a CONTAMINATED file without the column says processes unknown, never 'none'",
         "cpu old: CONTAMINATED" in out and "processes unknown" in out)

case("proc_top: % of one core by comm between two scans, highest first; a pid new since the base counts from 0",
     gt.proc_top((10.0, {1: ("gcloud", 100), 2: ("gh", 50)}), (10.5, {1: ("gcloud", 150), 2: ("gh", 55), 3: ("gcloud", 10), 4: ("x y,z", 20)}), 100)
     == "gcloud:120,x_y_z:40,gh:10")
case("proc_top: a base older than MAX_SCAN_GAP is no base (the gap's work is not one sample's)",
     gt.proc_top((10.0, {1: ("builder", 0)}), (10.0 + gt.MAX_SCAN_GAP + 0.1, {1: ("builder", 300)}), 100) == "")
case("proc_top: no base -> empty", gt.proc_top(None, (1.0, {1: ("a", 5)}), 100) == "")


def burning_run(root, cpu_max="0.5"):
    """record --pid 4242 --cpu-max 0.5 for ~1 s while the fake /proc advances: 1.8 cores busy of 2 CPUs, the server 0.5, gcloud 1.0"""
    import threading
    fake_sysfs(root)
    stop, t0 = [], time.time()

    def tick():
        while not stop:
            dt = time.time() - t0
            for rel, text in (("proc/4242/stat", stat(4242, "loom-serve", 1, utime=int(50 * dt))),
                              ("proc/5000/stat", stat(5000, "gcloud", 1, utime=int(100 * dt))),
                              ("proc/stat", f"cpu  {int(180 * dt)} 0 0 {int(20 * dt)} 0 0 0 0 0 0\ncpu0 1 0 0 0\ncpu1 1 0 0 0\n")):
                put(root, rel + ".tmp", text)
                os.replace(os.path.join(root, rel + ".tmp"), os.path.join(root, rel))
            time.sleep(0.01)
    th = threading.Thread(target=tick)
    th.start()
    time.sleep(0.05)
    out = os.path.join(root, "b.tel.tsv")
    p = subprocess.Popen([sys.executable, TOOL, "--root", root, "record", out, "--pid", "4242", "--cpu-max", cpu_max])
    time.sleep(1.0)
    p.terminate(); p.wait()
    stop.append(1); th.join()
    return [l.rstrip("\n").split("\t") for l in open(out)]


with tempfile.TemporaryDirectory() as root:
    rows = burning_run(root)
    tops = [r[12] for r in rows if len(r) >= 13 and r[12]]
    g = [int(x.split(":")[1]) for t in tops for x in t.split(",") if x.startswith("gcloud:")]
    case("record: flagged samples name the other process (gcloud ~100 % of a core) in the 13th column",
         len(tops) >= 3 and g and 60 <= sorted(g)[len(g) // 2] <= 140)
    case("record: the --pid tree is not named (the server's own CPU is not other)", not any("loom-serve" in t for t in tops))
with tempfile.TemporaryDirectory() as root:
    rows = burning_run(root, cpu_max="5")
    case("record: below record's --cpu-max no scan runs (the column stays empty)", rows and all(len(r) == 13 and r[12] == "" for r in rows))

# Other GPU clients beside the run (HRX-like E631: served flash2 dispatches ran 1.2-1.8x slow on some nights with memory-placement
# leads refuted; desktop clients time-sharing the GPU are the next hypothesis, and busy % cannot say whose work it was). The
# recorder snapshots every amdgpu DRM client's engine counters (/proc/PID/fdinfo, cumulative ns per client) and every KFD process
# (/sys/class/kfd/kfd/proc: compute clients whose engine time no counter exposes) into OUT.clients.jsonl; the summary prints one
# `gpu LABEL:` line, and only `clean` is trusted by agent_ab_summary / events_ab.
FDINFO = "pos:\t0\nflags:\t02100002\ndrm-driver:\t{drv}\ndrm-client-id:\t{cid}\ndrm-pdev:\t0000:c6:00.0\n{eng}"


def drm_fd(root, pid, fd, comm, cid, eng, drv="amdgpu", target="/dev/dri/renderD128"):
    put(root, f"proc/{pid}/comm", comm + "\n")
    put(root, f"proc/{pid}/fdinfo/{fd}", FDINFO.format(drv=drv, cid=cid, eng="".join(f"drm-engine-{k}:\t{v} ns\n" for k, v in eng.items())))
    os.makedirs(os.path.join(root, f"proc/{pid}/fd"), exist_ok=True)
    link = os.path.join(root, f"proc/{pid}/fd/{fd}")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(target, link)


def fake_clients(root):
    fake_sysfs(root)
    ms = 1000000
    drm_fd(root, 100, 5, "chrome", 7, {"gfx": 10 * ms, "compute": 0})        # one client, two fds (dup / fork): counted once
    drm_fd(root, 100, 6, "chrome", 7, {"gfx": 10 * ms, "compute": 0})
    drm_fd(root, 100, 3, "chrome", 7, {"gfx": 999 * ms}, target="/dev/null")   # not a DRM file: never read as one
    drm_fd(root, 150, 9, "chrome-gpu", 7, {"gfx": 10 * ms, "compute": 0})    # the same client passed to a second process: lowest pid owns it
    drm_fd(root, 200, 4, "ptyxis", 9, {"gfx": 50 * ms})
    drm_fd(root, 250, 4, "Xwayland", 30, {"gfx": 300 * ms})                 # its counter resets during the run (busy_desktop)
    drm_fd(root, 300, 6, "loom-serve", 11, {"dma": 1 * ms})                  # the measured server (--pid 300): excluded
    drm_fd(root, 500, 4, "otherdrv", 13, {"render": 7 * ms}, drv="i915")      # another driver's GPU
    os.makedirs(os.path.join(root, "proc/400/fd"))                            # another user's process: fd/ unreadable
    put(root, "proc/400/comm", "Xorg\n")
    os.chmod(os.path.join(root, "proc/400/fd"), 0)
    os.makedirs(os.path.join(root, "sys/class/kfd/kfd/proc/300"))             # the server's own KFD entry


def clients_run(root, change, kill=False):
    """record with --pid 300 for ~1 s; change(root) half way; SIGTERM (how agent_ab / events_ab stop it) or SIGKILL"""
    out = os.path.join(root, "c.tel.tsv")
    p = subprocess.Popen([sys.executable, TOOL, "--root", root, "record", out, "--pid", "300"])
    time.sleep(0.6)
    change(root)
    time.sleep(0.4)
    p.kill() if kill else p.terminate()
    p.wait()
    return out


def busy_desktop(root):
    ms = 1000000
    drm_fd(root, 100, 5, "chrome", 7, {"gfx": 610 * ms, "compute": 0})       # +600 ms, seen through both fds
    drm_fd(root, 100, 6, "chrome", 7, {"gfx": 610 * ms, "compute": 0})
    drm_fd(root, 150, 9, "chrome-gpu", 7, {"gfx": 610 * ms, "compute": 0})   # the same client through a second pid: once, as chrome 100
    drm_fd(root, 200, 4, "ptyxis", 9, {"gfx": 51 * ms})                       # +1 ms
    drm_fd(root, 250, 4, "Xwayland", 30, {"gfx": 0})                          # a counter that went down (-300 ms) subtracts nothing
    drm_fd(root, 500, 4, "otherdrv", 13, {"render": 2007 * ms}, drv="i915")   # another driver's GPU, busy: not this GPU's client
    drm_fd(root, 300, 6, "loom-serve", 11, {"dma": 5001 * ms})                # the server: +5 s, not another client
    drm_fd(root, 600, 8, "gnome-shell", 21, {"gfx": 49 * ms})                 # a client opened during the run: from 0


uid0 = os.geteuid() == 0
with tempfile.TemporaryDirectory() as root:
    fake_clients(root)
    tsv = clients_run(root, lambda r: drm_fd(r, 200, 4, "ptyxis", 9, {"gfx": 51 * 1000000}))
    rc, out, _ = run("summary", tsv, "h1-a")
    g = [l for l in out.splitlines() if l.startswith("  gpu h1-a: ")]
    case("clients: a 1 ms terminal blip in ~1 s is clean (below 1 % of wall), one gpu line", rc == 0 and len(g) == 1
         and g[0].startswith("  gpu h1-a: clean: ") and "ptyxis 200 1.0 ms" in g[0])
    case("clients: unreadable processes counted, never skipped silently", uid0 or "unreadable 1 " in out)
    case("clients: the gpu line comes before the cpu line (a summary that stops early leaves no cpu line: untrusted)",
         -1 < out.find("  gpu h1-a:") < out.find("  cpu h1-a:"))
    cj = tsv[:-4] + ".clients.jsonl"
    snaps = [json.loads(l) for l in open(cj)] if os.path.exists(cj) else []
    case("record: a snapshot at start and a final one on SIGTERM", len(snaps) == 2)

with tempfile.TemporaryDirectory() as root:
    fake_clients(root)
    tsv = clients_run(root, busy_desktop)
    rc, out, _ = run("summary", tsv, "h2-b")
    g = ([l for l in out.splitlines() if l.startswith("  gpu h2-b: ")] or [""])[0]
    case("clients: 650 ms of other engine time in ~1 s -> GPU-CONTAMINATED naming chrome first", rc == 0
         and g.startswith("  gpu h2-b: GPU-CONTAMINATED (chrome 100 600.0 ms"))
    case("clients: two fds of one drm-client-id counted once (600 ms, not 1200)", "chrome 100 600.0 ms" in g and "1200" not in g)
    case("clients: a client id held by two pids belongs to the lowest pid, counted once", "chrome-gpu" not in g)
    case("clients: a counter that went down (a reset) subtracts nothing from the total", "Xwayland" not in g)
    case("clients: the measured server (--pid) is not another client", "loom-serve" not in g and "5000" not in g)
    case("clients: a client opened during the run counts from 0", "gnome-shell 600 49.0 ms" in g)
    case("clients: other drivers (busy during the run) and non-DRM fds are not read", "otherdrv" not in g and "999" not in g
         and "2000" not in g)
    case("clients: total other engine time 650.0 ms", "other GPU clients 650.0 ms" in g)
    rc, out, _ = run("summary", tsv, "h2-b", "--gpu-max", "90")
    case("clients: --gpu-max sets the share of wall (650 ms in ~1 s is clean below 90 %)", "  gpu h2-b: clean: " in out
         and "flag above 90 %" in out)

with tempfile.TemporaryDirectory() as root:
    # a second compute client (another loom-serve, a HIP probe) uses /dev/kfd: no engine counter shows its time, so its presence
    # alone flags the run (a gate fails closed on what it cannot measure)
    fake_clients(root)
    tsv = clients_run(root, lambda r: os.makedirs(os.path.join(r, "sys/class/kfd/kfd/proc/700")) or put(r, "proc/700/comm", "llama-server\n"))
    rc, out, _ = run("summary", tsv, "h1-k")
    case("clients: another KFD process during the run -> GPU-CONTAMINATED (unmeasured)", "  gpu h1-k: GPU-CONTAMINATED (kfd llama-server 700" in out)

with tempfile.TemporaryDirectory() as root:
    fake_clients(root)
    tsv = clients_run(root, busy_desktop, kill=True)
    rc, out, _ = run("summary", tsv, "h1-x")
    case("clients: killed before its final snapshot -> unknown, never clean", "  gpu h1-x: unknown" in out)
    if os.path.exists(tsv[:-4] + ".clients.jsonl"):
        os.remove(tsv[:-4] + ".clients.jsonl")
    rc, out, _ = run("summary", tsv, "h1-x")
    case("clients: a tel.tsv recorded before client snapshots (no .clients.jsonl) -> gpu unknown, the rest unchanged",
         rc == 0 and "  gpu h1-x: unknown (no GPU client record" in out and "telemetry h1-x:" in out)

with tempfile.TemporaryDirectory() as root:
    # periodic snapshots (GPU_TEL_CLIENT_PERIOD, 5 s by default, shortened here): a client that exits mid-run keeps the engine
    # time seen up to its last snapshot; without the periodic ones only start and end exist and its time is lost
    fake_clients(root)
    drm_fd(root, 800, 4, "short-lived", 40, {"gfx": 0})
    out_p = os.path.join(root, "p.tel.tsv")
    p = subprocess.Popen([sys.executable, TOOL, "--root", root, "record", out_p, "--pid", "300"],
                         env=dict(os.environ, GPU_TEL_CLIENT_PERIOD="0.2"))
    time.sleep(0.3)
    drm_fd(root, 800, 4, "short-lived", 40, {"gfx": 40 * 1000000})
    time.sleep(0.6)                                                           # >= 2 periodic snapshots see the 40 ms
    shutil.rmtree(os.path.join(root, "proc/800"))                             # the client exits
    time.sleep(0.4)
    p.terminate(); p.wait()
    rc, out, _ = run("summary", out_p, "h1-p")
    case("clients: periodic snapshots between start and end (period crossed)", len(open(out_p[:-4] + ".clients.jsonl").readlines()) >= 4)
    case("clients: a client that exited mid-run keeps its time up to its last snapshot", "short-lived 800 40.0 ms" in out)

with tempfile.TemporaryDirectory() as root:
    # an engine counter in a unit or shape this parser does not know (a kernel that changes fdinfo) is not read as 0: unknown
    fake_clients(root)
    put(root, "proc/200/fdinfo/4", FDINFO.format(drv="amdgpu", cid=9, eng="drm-engine-gfx:\t51 us\n"))
    tsv = clients_run(root, lambda r: None)
    rc, out, _ = run("summary", tsv, "h1-u")
    case("clients: an unparsed drm-engine line -> unknown (fail closed), naming the file", "  gpu h1-u: unknown (a client snapshot failed: "
         "unparsed engine line" in out and "proc/200/fdinfo/4" in out)

# agent_ab_summary: which tel.txt lines make a bench UNTRUSTED (HRX-like E415 for CPU; E631 for other GPU clients)
def bench(root, tels):
    """a finished 4-half bench in root with equal-length turns on both arms and the given tel.txt per tag"""
    for h, turns in (("h1", (0, 4, 8, 12)), ("h2", (2, 6, 10, 14))):
        for pkg, gen in (("a", 1.0), ("b", 1.0)):
            rows = [{"turn": t, "out": 100, "gen_s": gen, "new": 1000, "ttft": 1.0} for t in turns]
            open(os.path.join(root, f"{h}-{pkg}.jsonl"), "w").write(json.dumps({"summary": {"label": pkg}, "rows": rows}) + "\n")
            open(os.path.join(root, f"{h}-{pkg}.env.diff"), "w").write("exit 0\n")   # the environment unchanged
            open(os.path.join(root, f"{h}-{pkg}.tel.txt"), "w").write(tels.get(f"{h}-{pkg}", tels["*"]).replace("TAG", f"{h}-{pkg}"))
    p = subprocess.run([sys.executable, os.path.join(HERE, "agent_ab_summary.py"), root, "a", "b", HERE, "0.01", "0.07"],
                       capture_output=True, text=True)
    return ([l for l in p.stdout.splitlines() if l.startswith("BENCH:")] or [p.stdout + p.stderr])[-1]


CPU_OK = "  cpu TAG: clean: other CPU (beside the server) median 0.00 cores\n"
GPU_OK = "  gpu TAG: clean: other GPU clients 1.0 ms in 600.0 s\n"
with tempfile.TemporaryDirectory() as root:
    case("agent_ab_summary: gpu and cpu clean -> a verdict", bench(root, {"*": GPU_OK + CPU_OK}).startswith("BENCH: TIE"))
    v = bench(root, {"*": GPU_OK + CPU_OK, "h2-b": "  gpu TAG: GPU-CONTAMINATED (chrome 1 900.0 ms): x\n" + CPU_OK})
    case("agent_ab_summary: a GPU-CONTAMINATED half -> UNTRUSTED naming GPU, not CPU", v.startswith("BENCH: UNTRUSTED")
         and "h2-b GPU-CONTAMINATED by other GPU clients" in v and "by CPU" not in v)
    v = bench(root, {"*": GPU_OK + CPU_OK, "h1-a": "  gpu TAG: unknown (no GPU client record)\n" + CPU_OK})
    case("agent_ab_summary: gpu unknown in a summary that has the line -> UNTRUSTED", "h1-a GPU clients unknown" in v)
    v = bench(root, {"*": GPU_OK + CPU_OK, "h1-a": GPU_OK + "  cpu TAG: unknown (no CPU columns)\n"})
    case("agent_ab_summary: a gpu 'clean:' line does not stand in for an unknown cpu line", "h1-a CPU unknown" in v)
    fix = open(os.path.join(HERE, "..", "kit", "fixtures", "tel_q205_1-e480.txt")).read().replace("1-e480", "TAG")
    v = bench(root, {"*": fix})
    case("agent_ab_summary: an old tel.txt (11-25, no gpu line) still re-analyses to a verdict", v.startswith("BENCH: TIE"))

print(f"{len(fails)} failed" if fails else "all passed")
sys.exit(1 if fails else 0)
