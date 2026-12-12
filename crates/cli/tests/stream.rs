//! Black-box tests never request model downloads.
use image::{Rgb, RgbImage};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_forensic-pdf"))
}

#[test]
fn invalid_arguments_and_missing_cache_fail_before_work() {
    let root = tempfile::tempdir().unwrap();
    for args in [
        &["ocr", "--stdin", "--jobs", "2", "--threads", "1"][..],
        &["ocr", "--stdin", "--review-below", "NaN"],
        &["ocr", "--stdin", "--max-mib", "0"],
        &["doctor"],
    ] {
        let out = cli()
            .env("FORENSIC_PDF_MODELS_DIR", root.path())
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
        assert!(!out.stderr.is_empty());
    }
    assert_eq!(root.path().read_dir().unwrap().count(), 0);
}

#[test]
#[ignore = "requires forensic-pdf setup --tiny"]
fn pooled_stream_flushes_before_eof_and_isolates_bad_jobs() {
    exercise_stream(false);
}

#[test]
#[ignore = "requires forensic-pdf setup --tiny"]
fn isolated_stream_publishes_reports_and_recovers_from_errors() {
    exercise_stream(true);
}

#[test]
#[ignore = "requires forensic-pdf setup --tiny and system fonts"]
fn rendered_pdf_lines_match_stream_and_published_report() {
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("fixtures");
    bench_synth::generate_full_testbed(&input).unwrap();
    let output = root.path().join("exports");
    let run = cli()
        .args([
            "ocr",
            "--tiny",
            "--isolate",
            "--stream-lines",
            "--threads",
            "1",
            "--max-pages",
            "1",
            "-o",
        ])
        .arg(&output)
        .arg(input.join("case_05_multipage_lucky_book.pdf"))
        .arg(input.join("case_02_poisoned_cmap.pdf"))
        .output()
        .unwrap();
    assert_eq!(run.status.code(), Some(1));
    let events: Vec<Value> = run
        .stdout
        .lines()
        .map(|s| serde_json::from_str(&s.unwrap()).unwrap())
        .collect();
    assert_eq!(events[0]["event"], "error");
    assert!(events[0]["error"].as_str().unwrap().contains("page count"));
    assert_eq!(events[1]["event"], "start");
    let lines: Vec<_> = events
        .iter()
        .filter(|e| e["event"] == "line")
        .enumerate()
        .map(|(i, e)| {
            assert_eq!(e["page_index"], 0);
            assert_eq!(e["line_index"], i);
            e["line"].clone()
        })
        .collect();
    assert!(lines
        .iter()
        .any(|l| l["text"].as_str().unwrap().contains("CONTRACT")));
    let page = &events[events.len() - 2];
    assert_eq!(page["event"], "page");
    assert_eq!(page["page"]["lines"], json!(lines));
    assert_eq!(events.last().unwrap()["event"], "done");
    assert_eq!(output.read_dir().unwrap().count(), 1);
    let dir = output.join("case_02_poisoned_cmap");
    let audit: Value = serde_json::from_slice(&fs::read(dir.join("audit.json")).unwrap()).unwrap();
    assert_eq!(audit["source_sha256"], events[1]["source_sha256"]);
    assert_eq!(audit["pages"][0], page["page"]);
    assert!(fs::read_to_string(dir.join("document.txt"))
        .unwrap()
        .contains("CONTRACT"));
}

fn exercise_stream(isolate: bool) {
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("blank.png");
    RgbImage::from_pixel(256, 128, Rgb([255; 3]))
        .save(&input)
        .unwrap();
    let output = root.path().join("reports");
    let mut cmd = cli();
    cmd.args(["ocr", "--tiny", "--stdin", "--jobs", "2"]);
    if isolate {
        cmd.arg("--isolate");
    }
    let mut child = cmd
        .arg("-o")
        .arg(&output)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut tx = child.stdin.take().unwrap();
    let mut rx = BufReader::new(child.stdout.take().unwrap())
        .lines()
        .map(|s| serde_json::from_str::<Value>(&s.unwrap()).unwrap());
    writeln!(tx, "{}", json!({"id":"one","path":input})).unwrap();
    // Receiving all events before EOF is essential for a long-running service.
    assert_eq!(rx.next().unwrap()["event"], "start");
    let page = rx.next().unwrap();
    assert_eq!(page["event"], "page");
    assert_eq!(page["page"]["no_text_detected"], true);
    let done = rx.next().unwrap();
    assert_eq!(done["event"], "done");
    assert_eq!(done["output_dir"], json!(output.join("one")));
    assert!(output.join("one/review.html").is_file());

    for id in ["one", "../escape", "two"] {
        writeln!(tx, "{}", json!({"id":id,"path":input})).unwrap();
    }
    writeln!(tx, "bad JSON").unwrap();
    drop(tx);
    let rest: Vec<_> = rx.collect();
    assert_eq!(rest.iter().filter(|e| e["event"] == "error").count(), 3);
    assert!(rest
        .iter()
        .any(|e| e["event"] == "done" && e["id"] == "two"));
    assert_eq!(child.wait().unwrap().code(), Some(1));
    assert!(!root.path().join("escape").exists());
    assert_eq!(output.read_dir().unwrap().count(), 2);
    let audit: Value =
        serde_json::from_slice(&fs::read(output.join("one/audit.json")).unwrap()).unwrap();
    assert_eq!(audit["review_count"], 1);
    assert!(output.join("one/evidence/p1.png").is_file());
    assert!(output.join("two/review.html").is_file());

    let mut cmd = cli();
    cmd.args(["ocr", "--tiny", "--fail-on-review", "--stream-only"]);
    if isolate {
        cmd.arg("--isolate");
    }
    let status = cmd
        .arg("-o")
        .arg(root.path().join("unused"))
        .arg(&input)
        .output()
        .unwrap();
    assert_eq!(status.status.code(), Some(3));
    assert!(!root.path().join("unused").exists());
}
