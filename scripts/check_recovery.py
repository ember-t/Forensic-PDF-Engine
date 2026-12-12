"""Kill one of our own OCR children and verify restart and report publication."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import psutil


def exercise(exe, pdf, out):
    # One slot forces the second request to use the same supervisor thread.
    cmd = [str(exe.resolve()), "ocr", "--tiny", "--stdin", "--isolate",
           "--jobs", "1", "--threads", "1", "--stream-lines", "-o", str(out)]
    if os.name == "nt":
        cmd.extend(["--cpu-percent", "20", "--commit-limit-mib", "768"])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    supervisor = psutil.Process(proc.pid)

    def submit(key):
        proc.stdin.write((json.dumps(dict(id=key, path=str(pdf.resolve()))) + "\n").encode())
        proc.stdin.flush()

    try:
        submit("interrupted")
        start = json.loads(proc.stdout.readline())
        assert start["event"] == "start" and start["pages"] >= 2, start
        worker, = supervisor.children()
        assert os.path.samefile(worker.exe(), exe) and worker.ppid() == proc.pid
        worker.kill()
        submit("recovered")
        proc.stdin.close()
        terminal = []
        for raw in proc.stdout:
            event = json.loads(raw)
            if event["event"] in ("error", "done"):
                terminal.append((event["id"], event["event"]))
        assert proc.wait(timeout=30) == 1
        assert terminal == [("interrupted", "error"), ("recovered", "done")], terminal
        assert list(out.iterdir()) == [out / "recovered"]
        audit = json.loads((out / "recovered" / "audit.json").read_bytes())
        assert len(audit["pages"]) == start["pages"]
        print(json.dumps(dict(terminal=terminal, pages_recovered=len(audit["pages"]),
                              partial_reports=0), indent=2))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("multi_page_pdf", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        exercise(args.exe, args.multi_page_pdf, Path(work))
