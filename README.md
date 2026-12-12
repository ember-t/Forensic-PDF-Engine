# Forensic PDF

[简体中文](README.zh-CN.md) · [Evaluation and deployment notes](docs/production.zh-CN.md) · [Per-page results](docs/ocr-results.json)

Local, streaming OCR for PDF, PNG and JPEG. Rust coordinates full-page PDF rendering with Hayro and runs PP-OCRv6 detection and recognition through the native ONNX Runtime CPU library. No Python, GPU, external PDF tool or cloud OCR service is required for inference.

## Quick start

```bash
cargo build --locked --release -p forensic-pdf-cli
target/release/forensic-pdf setup --tiny
target/release/forensic-pdf doctor --tiny
target/release/forensic-pdf ocr input.pdf --tiny --stream-lines -o results
```

On Windows use `.\target\release\forensic-pdf.exe`. The provisioner supports x86-64 Windows and x86-64 GNU/Linux. `setup` downloads version-pinned assets and verifies SHA-256 digests. Inference works offline and refuses corrupt or missing files. Set `FORENSIC_PDF_MODELS_DIR` to choose the cache. Run `setup` and `ocr` without `--tiny` for the larger Small model and vocabulary.

Open `results/input/review.html` for flagged lines and evidence. Each completed job publishes plain text, literal Markdown, structured `audit.json` and a review report under a new directory. Existing jobs are preserved. Use `--stream-only` to avoid report files.

## Bounded workers

```bash
printf '%s\n' '{"id":"a","path":"a.pdf"}' '{"id":"b","path":"b.jpg"}' |
  target/release/forensic-pdf ocr --tiny --stdin --isolate --jobs 2 --threads 2 --stream-lines -o results
```

Keep stdin open to submit more jobs. Read UTF-8 NDJSON concurrently on stdout. Use unique IDs. Each job emits `start`, optional `line` events, `page` events containing all lines, and `done` or `error`. Events can interleave across documents. Treat partial events as provisional until `done`. Empty pages are flagged. Exit codes are 0 for completion, 1 for failure, 2 for argument errors, and 3 with `--fail-on-review` when only review items remain.

The total inference thread budget is shared by workers. Each worker processes one page at a time. The queue holds at most one pending path per worker. Start with one worker on small machines. With `--isolate`, each slot reuses a child process. A crash or page timeout fails the current document. The next document starts a replacement child.

Windows supports `--cpu-percent` and `--commit-limit-mib` via Job Objects. In isolated mode, the CPU cap covers the group and the commit limit divided by the worker count applies separately to each process. Budget extra memory for the supervisor. Process limits can interrupt jobs. Sandbox untrusted files and budget for native allocations, PDF streams and output size.

## Scope and verification

The OCR pipeline targets horizontal text. Dense handwritten notes, vertical scripts, reading order, mathematical notation and table structure still need review. It does not reconstruct semantic tables or LaTeX. See the [evaluation](docs/production.zh-CN.md) for the public-page comparison with RapidOCR and a separate concurrency test.

The experimental English `analyze` path and the synthetic `benchmark` require `setup --legacy`. The [historical ablation](BENCHMARK.md) uses annotated regions. Its 98.43% composite is specific to ten generated PDFs. No official OmniDocBench or olmOCR-bench result is claimed. The React workbench displays static fixtures.

```bash
cargo test --release --locked --workspace
# Include the model integration tests after setup --tiny and setup --legacy
cargo test --release --locked --workspace -- --include-ignored
npm install
npm run lint
npm test
npm run build
```
