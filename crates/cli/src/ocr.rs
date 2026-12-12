//! Bounded offline inference. Queue paths, never decoded pages. stdout is NDJSON.
mod isolate;
mod order;
mod raster;
mod report;
#[cfg(windows)]
mod windows_limits;
use anyhow::{bail, ensure, Context, Result};
use clap::Args;
use doc_ir::BBoxNorm;
use image::{ImageDecoder, ImageFormat, ImageReader, Rgb, RgbImage};
use neural_tribunal::ppocr_v6::PageOcr;
use pdf_forensics::PdfForensicUnpacker;
use report::Report;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, BufRead, Cursor, Read, Write};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;
use vision_phys::diffusion::denoise_line;

#[derive(Args, Debug)]
pub struct Options {
    /// Files or non-recursive directories (PDF, PNG and JPEG)
    #[arg(required_unless_present = "stdin", conflicts_with = "stdin")]
    inputs: Vec<PathBuf>,
    /// Use PP-OCRv6 Tiny and a 1088-pixel detector for low-power machines
    #[arg(long)]
    tiny: bool,
    /// Read one JSON object per line with "id" and "path" until EOF
    #[arg(long)]
    stdin: bool,
    /// Publish each successful job under OUTPUT_DIR/ID (never overwrite)
    #[arg(short, long, default_value = "artifacts/ocr")]
    output_dir: PathBuf,
    /// Only emit NDJSON events, without writing reports
    #[arg(long)]
    stream_only: bool,
    /// Additionally emit each recognized line immediately, before the page event
    #[arg(long)]
    stream_lines: bool,
    /// Read left-to-right across rows, disabling automatic column detection
    #[arg(long)]
    row_order: bool,
    /// Page timeout in seconds. Cooperative in-process, enforced externally with --isolate
    #[arg(long, default_value_t = 90, value_parser = clap::value_parser!(u32).range(1..=3600))]
    page_timeout: u32,
    /// Concurrent documents. Each worker holds its own model sessions
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=4))]
    jobs: u32,
    /// Reuse a separate child process per worker. Replace it on crash or hard page timeout
    #[arg(long)]
    isolate: bool,
    /// Total inference thread budget, divided between workers
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(1..=16))]
    threads: u32,
    /// Windows Job Object CPU hard cap as a percentage of aggregate CPU time
    #[cfg(windows)]
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=100))]
    cpu_percent: Option<u32>,
    /// Windows commit cap in MiB. Split equally per worker with --isolate
    #[cfg(windows)]
    #[arg(long, value_parser = clap::value_parser!(u32).range(512..=65536))]
    commit_limit_mib: Option<u32>,
    #[arg(long, default_value_t = 150, value_parser = clap::value_parser!(u32).range(72..=300))]
    dpi: u32,
    #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u32).range(1..=512))]
    max_mib: u32,
    #[arg(long, default_value_t = 500, value_parser = clap::value_parser!(u32).range(1..=5000))]
    max_pages: u32,
    /// Mean recognition score below which a line requires review
    #[arg(long, default_value_t = 0.90)]
    review_below: f32,
    /// Maximum uncertain crops per page to re-read after anisotropic diffusion
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(0..=32))]
    diffusion_retries: u32,
    /// Exit 3 if any successful job needs review, after all jobs finish
    #[arg(long)]
    fail_on_review: bool,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Job {
    id: String,
    path: PathBuf,
}

#[derive(Serialize)]
struct Line {
    text: String,
    bbox_norm: BBoxNorm,
    angle_deg: f32,
    detection_score: f32,
    confidence: f32,
    weakest_token: f32,
    needs_review: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    evidence_crop: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    diffusion_candidate: Option<Candidate>,
}

#[derive(Serialize)]
struct Candidate {
    text: String,
    confidence: f32,
}

#[derive(Serialize)]
struct Page {
    page_index: usize,
    width_px: u32,
    height_px: u32,
    elapsed_ms: u128,
    review_count: usize,
    no_text_detected: bool,
    column_split_x: Option<f32>,
    lines: Vec<Line>,
}

// Serialize f32 fields directly, just as audit.json does. Converting to
// serde_json::Value first would widen them to f64 and change their decimals.
#[derive(Serialize)]
#[serde(tag = "event", rename_all = "lowercase")]
enum Preview<'a> {
    Line {
        id: &'a str,
        page_index: usize,
        line_index: usize,
        line: &'a Line,
    },
    Page {
        id: &'a str,
        page: &'a Page,
    },
}

fn emit(event: impl Serialize) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &event)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}

pub(super) fn validate_id(id: &str) -> Result<()> {
    ensure!(
        !id.is_empty()
            && id.len() <= 200
            && id != "."
            && id != ".."
            && !id.ends_with([' ', '.'])
            && !id
                .chars()
                .any(|c| c.is_control() || "/\\:*?\"<>|".contains(c)),
        "invalid job id: use a single filename component, up to 200 UTF-8 bytes"
    );
    Ok(())
}

fn image_from_bytes(bytes: &[u8]) -> Result<RgbImage> {
    let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    ensure!(
        matches!(reader.format(), Some(ImageFormat::Png | ImageFormat::Jpeg)),
        "expected PDF, PNG or JPEG"
    );
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(16384);
    limits.max_image_height = Some(16384);
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);
    let mut decoder = reader.into_decoder()?;
    let (w, h) = decoder.dimensions();
    let orientation = decoder.orientation()?;
    let pixels = u64::from(w) * u64::from(h);
    let mut img = if pixels > 12_000_000 && bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        drop(decoder);
        ensure!(pixels <= 100_000_000, "PNG exceeds 100 MP");
        image::DynamicImage::ImageRgb8(raster::reduce_png(bytes, 6_000_000)?)
    } else {
        ensure!(pixels <= 24_000_000, "image exceeds 24 MP");
        image::DynamicImage::from_decoder(decoder)?
    };
    img.apply_orientation(orientation);
    if !img.color().has_alpha() {
        return Ok(img.into_rgb8());
    }
    let rgba = img.into_rgba8();
    Ok(RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let p = rgba.get_pixel(x, y);
        let a = p[3] as u16;
        Rgb([0, 1, 2].map(|c| (255 - (255 - p[c] as u16) * a / 255) as u8))
    }))
}

fn check_time(start: Instant, opts: &Options) -> Result<()> {
    ensure!(
        start.elapsed().as_secs() < u64::from(opts.page_timeout),
        "page exceeded {} s timeout",
        opts.page_timeout
    );
    Ok(())
}

fn recognize(
    ocr: &mut PageOcr,
    image: &RgbImage,
    page_index: usize,
    opts: &Options,
    report: &mut Option<Report>,
    id: &str,
    start: Instant,
) -> Result<Page> {
    let mut lines = Vec::new();
    let mut retries = opts.diffusion_retries;
    check_time(start, opts)?;
    let mut detections = ocr.detect(image)?;
    let column_split_x = if opts.row_order {
        None
    } else {
        order::columns(&mut detections, |d| d.bbox)
    };
    for (index, det) in detections.into_iter().enumerate() {
        check_time(start, opts)?;
        let crop = det.crop(image);
        let pred = ocr.recognize(&crop)?;
        let needs_review = pred.text.is_empty()
            || pred.mean < opts.review_below
            || pred.weakest < 0.50
            || det.score < 0.60
            || det.bbox.height() > det.bbox.width() * 2.;
        let mut line = Line {
            text: pred.text,
            bbox_norm: det.bbox,
            angle_deg: det.angle,
            detection_score: det.score,
            confidence: pred.mean,
            weakest_token: pred.weakest,
            needs_review,
            evidence_crop: None,
            diffusion_candidate: None,
        };
        if needs_review {
            if let Some(writer) = report {
                line.evidence_crop = Some(writer.crop(&crop, page_index, index)?);
            }
            // Keep both readings. A locally higher score alone never clears the review flag.
            if retries > 0 && crop.width() * crop.height() <= 512_000 {
                check_time(start, opts)?;
                retries -= 1;
                let alt = ocr.recognize(&denoise_line(&crop))?;
                line.diffusion_candidate = Some(Candidate {
                    text: alt.text,
                    confidence: alt.mean,
                });
            }
        }
        if opts.stream_lines {
            emit(Preview::Line {
                id,
                page_index,
                line_index: index,
                line: &line,
            })?;
        }
        lines.push(line);
    }
    check_time(start, opts)?;
    let no_text_detected = lines.iter().all(|l| l.text.is_empty());
    let review_count = lines
        .iter()
        .filter(|l| l.needs_review)
        .count()
        .max(no_text_detected as usize);
    Ok(Page {
        page_index,
        width_px: image.width(),
        height_px: image.height(),
        elapsed_ms: start.elapsed().as_millis(),
        review_count,
        no_text_detected,
        column_split_x,
        lines,
    })
}

fn process(job: &Job, opts: &Options, engine: &mut PageOcr) -> Result<usize> {
    let start = Instant::now();
    validate_id(&job.id)?;
    ensure!(job.path.is_file(), "expected a regular input file");
    let file = File::open(&job.path)?;
    let limit = u64::from(opts.max_mib) << 20;
    ensure!(
        file.metadata()?.len() <= limit,
        "input exceeds {} MiB",
        opts.max_mib
    );
    let mut bytes = Vec::with_capacity(file.metadata()?.len().min(limit) as usize);
    file.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= limit, "input grew beyond size limit");
    let hash = hex::encode(Sha256::digest(&bytes));
    let (pdf, mut image) = if bytes.starts_with(b"%PDF-") {
        (Some(PdfForensicUnpacker::from_bytes(bytes)?), None)
    } else {
        let image = image_from_bytes(&bytes)?;
        drop(bytes);
        (None, Some(image))
    };
    let count = pdf.as_ref().map_or(1, PdfForensicUnpacker::page_count);
    ensure!(
        (1..=opts.max_pages as usize).contains(&count),
        "page count {count} outside 1..{}",
        opts.max_pages
    );
    let mut report = if opts.stream_only {
        None
    } else {
        Some(Report::new(&opts.output_dir, &job.id, &hash, opts)?)
    };
    emit(
        json!({"event":"start","id":job.id,"pages":count,"source_sha256":hash,
        "model":if opts.tiny { "PP-OCRv6_tiny" } else { "PP-OCRv6_small" }}),
    )?;
    let mut reviews = 0;
    for page_index in 0..count {
        let t0 = if page_index == 0 {
            start
        } else {
            Instant::now()
        };
        let rgb = match &pdf {
            Some(doc) => doc
                .render_page_rgb(page_index, opts.dpi as f32)
                .with_context(|| format!("render page {}", page_index + 1))?,
            None => image.take().context("missing image")?,
        };
        let page = recognize(engine, &rgb, page_index, opts, &mut report, &job.id, t0)
            .with_context(|| format!("recognize page {}", page_index + 1))?;
        reviews += page.review_count;
        if let Some(writer) = &mut report {
            writer.page(&page, &rgb)?;
        }
        emit(Preview::Page {
            id: &job.id,
            page: &page,
        })?;
    }
    let output = report.map(|writer| writer.commit(reviews)).transpose()?;
    emit(
        json!({"event":"done","id":job.id,"pages":count,"review_count":reviews,
                "elapsed_ms":start.elapsed().as_millis(),"output_dir":output}),
    )?;
    Ok(reviews)
}

fn read_request(reader: &mut impl BufRead) -> io::Result<Option<Result<Job>>> {
    // Cap even a malformed or unterminated request. Drain its remainder before resuming.
    const LIMIT: u64 = 16384;
    let mut line = Vec::new();
    if reader.take(LIMIT + 1).read_until(b'\n', &mut line)? == 0 {
        return Ok(None);
    }
    if line.len() as u64 > LIMIT {
        if !line.ends_with(b"\n") {
            reader.skip_until(b'\n')?;
        }
        return Ok(Some(Err(anyhow::anyhow!("request exceeds 16 KiB"))));
    }
    Ok(Some(
        serde_json::from_slice(&line).context("expected JSON with id and path"),
    ))
}

fn enqueue(opts: &Options, sender: mpsc::SyncSender<Result<Job>>) -> Result<()> {
    let mut submitted = 0;
    let mut send = |job| -> Result<()> {
        sender
            .send(job)
            .map_err(|_| anyhow::anyhow!("workers stopped"))?;
        submitted += 1;
        Ok(())
    };
    if opts.stdin {
        let mut stdin = io::stdin().lock();
        while let Some(request) = read_request(&mut stdin)? {
            send(request)?;
        }
    } else {
        let submit = |path: PathBuf| -> Result<Job> {
            let id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .context("invalid filename")?
                .to_owned();
            Ok(Job { id, path })
        };
        for path in &opts.inputs {
            if path.is_dir() {
                for entry in fs::read_dir(path)? {
                    let entry = entry?;
                    let file = entry.path();
                    if entry.file_type()?.is_file()
                        && file.extension().and_then(|s| s.to_str()).is_some_and(|s| {
                            matches!(
                                s.to_ascii_lowercase().as_str(),
                                "pdf" | "jpg" | "jpeg" | "png"
                            )
                        })
                    {
                        send(submit(file))?;
                    }
                }
            } else {
                send(submit(path.to_owned()))?;
            }
        }
    }
    ensure!(submitted > 0 || opts.stdin, "no supported inputs");
    Ok(())
}

pub fn run(opts: Options) -> Result<u8> {
    ensure!(
        (0.0..=1.0).contains(&opts.review_below),
        "--review-below must be 0..1"
    );
    ensure!(
        opts.threads >= opts.jobs,
        "--threads must be at least --jobs"
    );
    #[cfg(windows)]
    let _job = windows_limits::apply(&opts)?;
    let engines = if opts.isolate {
        (0..opts.jobs).map(|_| None).collect::<Vec<_>>()
    } else {
        PageOcr::load_workers(
            &neural_tribunal::default_cache_dir(),
            (opts.threads / opts.jobs) as usize,
            opts.tiny,
            opts.jobs as usize,
        )?
        .into_iter()
        .map(Some)
        .collect()
    };
    let (sender, receiver) = mpsc::sync_channel::<Result<Job>>(opts.jobs as usize);
    let inbox = Arc::new(Mutex::new(receiver));
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for mut engine in engines {
            let (inbox, opts) = (Arc::clone(&inbox), &opts);
            workers.push(scope.spawn(move || -> Result<(usize, usize)> {
                let mut slot = isolate::Slot::default();
                let (mut errors, mut reviews) = (0, 0);
                loop {
                    let request = inbox.lock().unwrap().recv();
                    let Ok(request) = request else { break };
                    let id = request.as_ref().ok().map(|job| job.id.clone());
                    let result = request.and_then(|job| {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                            || match &mut engine {
                                Some(local) => process(&job, opts, local),
                                None => slot.process(&job, opts),
                            },
                        ))
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("document processing panicked")))
                    });
                    match result {
                        Ok(count) => reviews += count,
                        Err(error) => {
                            errors += 1;
                            emit(json!({"event":"error","id":id,"error":format!("{error:#}")}))?;
                        }
                    }
                }
                Ok((errors, reviews))
            }));
        }
        drop(inbox);
        let queued = enqueue(&opts, sender);
        let (mut errors, mut reviews) = (0, 0);
        for worker in workers {
            let Ok(result) = worker.join() else {
                bail!("worker panicked")
            };
            let (e, r) = result?;
            errors += e;
            reviews += r;
        }
        queued?;
        Ok(if errors > 0 {
            1
        } else if opts.fail_on_review && reviews > 0 {
            3
        } else {
            0
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_input_resumes_after_invalid_requests() {
        let mut s = vec![b'a'; 20000];
        s.extend_from_slice(b"\n{}\n{\"id\":\"x\",\"path\":\"in.pdf\"}\n");
        let mut reader = Cursor::new(s);
        assert!(read_request(&mut reader).unwrap().unwrap().is_err());
        assert!(read_request(&mut reader).unwrap().unwrap().is_err());
        assert_eq!(read_request(&mut reader).unwrap().unwrap().unwrap().id, "x");
        assert!(read_request(&mut reader).unwrap().is_none());
    }
    #[test]
    fn output_id_is_one_component() {
        for id in ["", "..", "../oops", "a/b", "a\\b", "D:x", "\n", "x."] {
            assert!(validate_id(id).is_err());
        }
        assert!(validate_id("档案 001").is_ok());
    }
}
