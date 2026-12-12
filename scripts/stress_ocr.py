"""Exercise the real CLI with simultaneous jobs and one bad request. Requires psutil."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import threading
from time import perf_counter
import psutil

parser = argparse.ArgumentParser()
parser.add_argument("exe", type=Path)
parser.add_argument("pdf", type=Path)
parser.add_argument("--count", type=int, default=12)
parser.add_argument("--jobs", type=int, default=2)
parser.add_argument("--threads", type=int, default=2)
parser.add_argument("--tiny", action="store_true")
parser.add_argument("--isolate", action="store_true")
parser.add_argument("--cpu-percent", type=int)
parser.add_argument("--commit-limit-mib", type=int)
args = parser.parse_args()
cmd = [str(args.exe.resolve()), "ocr", "--stdin", "--stream-lines", "--stream-only",
       "--jobs", str(args.jobs), "--threads", str(args.threads)]
if args.tiny:
    cmd.append("--tiny")
if args.isolate:
    cmd.append("--isolate")
if os.name == "nt":
    if args.cpu_percent:
        cmd.extend(["--cpu-percent", str(args.cpu_percent)])
    if args.commit_limit_mib:
        cmd.extend(["--commit-limit-mib", str(args.commit_limit_mib)])

start = perf_counter()
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
monitor = psutil.Process(proc.pid)
peak = 0
stop = threading.Event()


def sample():
    global peak
    while not stop.wait(0.05):
        try:
            rss = monitor.memory_info().rss
            if args.isolate:
                for child in monitor.children():
                    try:
                        rss += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
            peak = max(peak, rss)
        except psutil.NoSuchProcess:
            return


def feed():
    with proc.stdin:
        for i in range(args.count):
            if i == args.count // 2:
                proc.stdin.write(b"invalid request\n")
            request = dict(id=f"doc-{i}", path=str(args.pdf.resolve()))
            proc.stdin.write((json.dumps(request) + "\n").encode())
            proc.stdin.flush()


threading.Thread(target=sample, daemon=True).start()
threading.Thread(target=feed, daemon=True).start()
active = {}
finished = {}
durations = []
failures = high_water = 0
first_line = first_page = None
try:
    for raw in proc.stdout:
        msg = json.loads(raw)
        key = msg["id"]
        kind = msg["event"]
        if kind == "error":
            assert key is None, msg
            failures += 1
        elif kind == "start":
            assert key not in active and key not in finished
            active[key] = dict(count=msg["pages"], pages=[], lines=[])
            high_water = max(high_water, len(active))
            assert high_water <= args.jobs
        elif kind == "line":
            if first_line is None:
                first_line = perf_counter() - start
            state = active[key]
            assert msg["page_index"] == len(state["pages"])
            assert msg["line_index"] == len(state["lines"])
            state["lines"].append(msg["line"]["text"])
        elif kind == "page":
            if first_page is None:
                first_page = perf_counter() - start
            state = active[key]
            page = msg["page"]
            assert page["page_index"] == len(state["pages"])
            assert state["lines"] == [line["text"] for line in page["lines"]]
            state["pages"].append(state["lines"])
            state["lines"] = []
            durations.append(page["elapsed_ms"])
        elif kind == "done":
            state = active.pop(key)
            assert msg["pages"] == len(state["pages"]) == state["count"]
            finished[key] = state["pages"]
        else:
            raise AssertionError(msg)
    assert proc.wait(timeout=30) == 1  # injected malformed request
    assert not active and failures == 1 and len(finished) == args.count
    assert first_line is not None and first_page is not None
    assert all(pages == finished["doc-0"] for pages in finished.values())
finally:
    stop.set()
    if proc.poll() is None:
        proc.kill()
elapsed = perf_counter() - start
print(json.dumps(dict(jobs=args.jobs, threads=args.threads, high_water=high_water,
                      isolate=args.isolate, tiny=args.tiny, cpu_percent=args.cpu_percent,
                      commit_limit_mib=args.commit_limit_mib,
                      documents=len(finished), pages=len(durations), injected_errors=failures,
                      first_line_s=round(first_line, 3), first_page_s=round(first_page, 3),
                      median_page_ms=statistics.median(durations), wall_s=round(elapsed, 3),
                      pages_per_s=round(len(durations) / elapsed, 3),
                      sampled_peak_rss_mib=round(peak / (1024**2), 1)), indent=2))
