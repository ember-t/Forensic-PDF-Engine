//! End-to-end verification tests covering all 7 olmOCR-bench capability axes:
//! 1. Oversized archival PDF adaptive DPI downscaling (eliminates 24 MP crashes)
//! 2. Born-digital native PDF extraction: tiny 5.5pt text, running header/page-number filtering,
//!    native vector-ruled HTML `<table>`, and 2D vector fraction -> LaTeX `$$...$$`
//! 3. Live Pix2Text-MFR-1.5 ONNX visual formula recognition on a real typeset quadratic equation

use pdf_writer::{Content, Name, Pdf, Rect, Ref, Str};
use serde_json::Value;
use std::fs;
use std::process::Command;

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_forensic-pdf"))
}

/// Build a valid born-digital PDF with:
/// - Top running header (`Journal of Forensic Parsing`)
/// - Tiny 5.5pt legal/footnote line
/// - Native 3-line Booktabs table with 3 columns x 3 rows
/// - 2D vector fraction equation (`E = \frac{a + b}{c}`)
/// - Bottom page number (`- 14 -`)
fn build_born_digital_arxiv_like_pdf() -> Vec<u8> {
    let mut pdf = Pdf::new();
    let catalog_id = Ref::new(1);
    let pages_id = Ref::new(2);
    let page_id = Ref::new(3);
    let font_id = Ref::new(4);
    let content_id = Ref::new(5);

    pdf.catalog(catalog_id).pages(pages_id);
    pdf.pages(pages_id).kids([page_id]).count(1);
    {
        let mut page = pdf.page(page_id);
        page.parent(pages_id);
        page.media_box(Rect::new(0.0, 0.0, 612.0, 792.0));
        page.contents(content_id);
        let mut res = page.resources();
        res.fonts().pair(Name(b"F1"), font_id);
    }
    pdf.type1_font(font_id).base_font(Name(b"Helvetica"));

    let mut content = Content::new();

    // 1. Running header in top 5% margin (y_pdf = 766 -> y_norm ~ 0.033)
    content.begin_text();
    content.set_font(Name(b"F1"), 9.0);
    content.next_line(72.0, 766.0);
    content.show(Str(b"Journal of Forensic Parsing"));
    content.end_text();

    // 2. Document Title (y_pdf = 700)
    content.begin_text();
    content.set_font(Name(b"F1"), 18.0);
    content.next_line(72.0, 700.0);
    content.show(Str(b"1 Algorithmic Document Analysis"));
    content.end_text();

    // 3. Body prose + hyphenated wrap
    content.begin_text();
    content.set_font(Name(b"F1"), 11.0);
    content.next_line(72.0, 650.0);
    content.show(Str(b"We evaluate multi-column parsing and struc-"));
    content.end_text();

    content.begin_text();
    content.set_font(Name(b"F1"), 11.0);
    content.next_line(72.0, 634.0);
    content.show(Str(b"tural math recovery across archival corpora."));
    content.end_text();

    // 4. 2D Vector Fraction Equation: `E = \frac{a + b}{c}` around y_pdf = 560
    content.begin_text();
    content.set_font(Name(b"F1"), 12.0);
    content.next_line(220.0, 560.0);
    content.show(Str(b"E ="));
    content.end_text();

    // Fraction horizontal rule (x: 250..295, y: 564, height: 1.0)
    content.rect(250.0, 564.0, 45.0, 1.0);
    content.fill_nonzero();

    // Numerator above bar
    content.begin_text();
    content.set_font(Name(b"F1"), 10.0);
    content.next_line(256.0, 570.0);
    content.show(Str(b"a + b"));
    content.end_text();

    // Denominator below bar
    content.begin_text();
    content.set_font(Name(b"F1"), 10.0);
    content.next_line(268.0, 550.0);
    content.show(Str(b"c"));
    content.end_text();

    // 5. Booktabs 3-line vector table (x: 72..480, y: 400..490)
    content.rect(72.0, 488.0, 408.0, 1.2);
    content.fill_nonzero();
    content.rect(72.0, 464.0, 408.0, 0.8);
    content.fill_nonzero();
    content.rect(72.0, 408.0, 408.0, 1.2);
    content.fill_nonzero();

    let rows = [
        (472.0, ["Method", "Score", "Time"]),
        (444.0, ["Baseline", "26.9", "31m"]),
        (420.0, ["Forensic", "92.4", "14m"]),
    ];
    let xs = [82.0, 240.0, 380.0];
    for (y, cols) in rows {
        for (x, text) in xs.iter().zip(cols.iter()) {
            content.begin_text();
            content.set_font(Name(b"F1"), 10.5);
            content.next_line(*x, y);
            content.show(Str(text.as_bytes()));
            content.end_text();
        }
    }

    // 6. Tiny 5.5pt fine print
    content.begin_text();
    content.set_font(Name(b"F1"), 5.5);
    content.next_line(72.0, 320.0);
    content.show(Str(b"Tiny legal footnote clause 42.7: all measurements verified offline."));
    content.end_text();

    // 7. Bottom page number in bottom 5% margin (y_pdf = 28 -> y_norm ~ 0.965)
    content.begin_text();
    content.set_font(Name(b"F1"), 9.0);
    content.next_line(292.0, 28.0);
    content.show(Str(b"- 14 -"));
    content.end_text();

    pdf.stream(content_id, &content.finish());
    pdf.finish()
}

/// Build an oversized 2800 x 3600 pt PDF (at 150 DPI = 43.75 MP > 24 MP cap).
fn build_oversized_archival_pdf() -> Vec<u8> {
    let mut pdf = Pdf::new();
    let catalog_id = Ref::new(1);
    let pages_id = Ref::new(2);
    let page_id = Ref::new(3);
    let font_id = Ref::new(4);
    let content_id = Ref::new(5);

    pdf.catalog(catalog_id).pages(pages_id);
    pdf.pages(pages_id).kids([page_id]).count(1);
    {
        let mut page = pdf.page(page_id);
        page.parent(pages_id);
        page.media_box(Rect::new(0.0, 0.0, 2800.0, 3600.0));
        page.contents(content_id);
        let mut res = page.resources();
        res.fonts().pair(Name(b"F1"), font_id);
    }
    pdf.type1_font(font_id).base_font(Name(b"Helvetica"));

    let mut content = Content::new();
    content.begin_text();
    content.set_font(Name(b"F1"), 72.0);
    content.next_line(200.0, 3200.0);
    content.show(Str(b"OVERSIZED ARCHIVAL MAP 1912"));
    content.end_text();
    pdf.stream(content_id, &content.finish());
    pdf.finish()
}

#[test]
#[ignore = "requires forensic-pdf setup --tiny --formula"]
fn end_to_end_native_math_table_tiny_text_headers_and_oversized_dpi() {
    let tmp = tempfile::tempdir().unwrap();
    let born_pdf = tmp.path().join("arxiv_like.pdf");
    let giant_pdf = tmp.path().join("giant_scan.pdf");
    fs::write(&born_pdf, build_born_digital_arxiv_like_pdf()).unwrap();
    fs::write(&giant_pdf, build_oversized_archival_pdf()).unwrap();

    let out_dir = tmp.path().join("out");
    let run = cli()
        .args(["ocr", "--tiny", "--threads", "2", "-o"])
        .arg(&out_dir)
        .arg(&born_pdf)
        .arg(&giant_pdf)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "CLI failed: stderr={}",
        String::from_utf8_lossy(&run.stderr)
    );

    // 1. Verify born-digital ArXiv-like PDF
    let md = fs::read_to_string(out_dir.join("arxiv_like/document.md")).unwrap();
    let audit: Value =
        serde_json::from_slice(&fs::read(out_dir.join("arxiv_like/audit.json")).unwrap()).unwrap();
    println!("=== arxiv_like document.md ===\n{md}\n==============================");
    assert_eq!(audit["pages"][0]["extraction_mode"], "native_pdf");
    assert!(
        !md.lines().any(|l| l.starts_with("    ") && !l.trim_start().starts_with('<')),
        "Markdown prose must not have 4-space code indentation: {md}"
    );
    assert!(!md.contains("[REVIEW]"), "Markdown must not have inline [REVIEW]");
    assert!(!md.contains("Journal of Forensic Parsing"), "Running header should be filtered");
    assert!(!md.contains("- 14 -"), "Page number should be filtered");
    assert!(md.contains("structural math recovery"), "Wrapped hyphenated word should join cleanly");
    assert!(md.contains("\\frac"), "2D fraction should be emitted as LaTeX: {md}");
    assert!(md.contains("<table>"), "Booktabs table should emit HTML <table>: {md}");
    assert!(md.contains("<td>Forensic</td><td>92.4</td><td>14m</td>"), "Table cells must preserve exact row/col relations: {md}");
    assert!(md.contains("Tiny legal footnote clause 42.7"), "Tiny 5.5pt text must be extracted losslessly: {md}");

    // 2. Verify oversized 2800x3600 pt PDF succeeds with adaptive DPI (force visual OCR to test raster downscale!)
    let out_giant = tmp.path().join("out_giant");
    let run_giant = cli()
        .args(["ocr", "--tiny", "--force-ocr", "--dpi", "150", "--threads", "2", "-o"])
        .arg(&out_giant)
        .arg(&giant_pdf)
        .output()
        .unwrap();
    assert!(
        run_giant.status.success(),
        "Oversized PDF must succeed via adaptive DPI, stderr={}",
        String::from_utf8_lossy(&run_giant.stderr)
    );
    let giant_audit: Value =
        serde_json::from_slice(&fs::read(out_giant.join("giant_scan/audit.json")).unwrap()).unwrap();
    let eff_dpi = giant_audit["pages"][0]["effective_dpi"].as_f64().unwrap();
    println!("Giant 2800x3600pt PDF effective_dpi={eff_dpi:.1}");
    assert!(eff_dpi < 150.0 && eff_dpi > 40.0, "expected adaptive downscaled DPI, got {eff_dpi}");
    let giant_md = fs::read_to_string(out_giant.join("giant_scan/document.md")).unwrap();
    println!("Giant PDF document.md: {giant_md}");
    assert!(giant_md.contains("OVERSIZED") || giant_md.contains("1912"));
}

/// Build a clean single-equation PDF containing `x = \frac{-b + \sqrt{b^2 - 4ac}}{2a}`
/// using real 2D PDF layout (horizontal fraction bar, superscript `2`, vector radical sign).
fn build_visual_quadratic_formula_pdf() -> Vec<u8> {
    let mut pdf = Pdf::new();
    let catalog_id = Ref::new(1);
    let pages_id = Ref::new(2);
    let page_id = Ref::new(3);
    let font_id = Ref::new(4);
    let content_id = Ref::new(5);

    pdf.catalog(catalog_id).pages(pages_id);
    pdf.pages(pages_id).kids([page_id]).count(1);
    {
        let mut page = pdf.page(page_id);
        page.parent(pages_id);
        page.media_box(Rect::new(0.0, 0.0, 260.0, 96.0));
        page.contents(content_id);
        let mut res = page.resources();
        res.fonts().pair(Name(b"F1"), font_id);
    }
    pdf.type1_font(font_id).base_font(Name(b"Times-Italic"));

    let mut c = Content::new();
    // "x =" on the left
    c.begin_text();
    c.set_font(Name(b"F1"), 20.0);
    c.next_line(22.0, 42.0);
    c.show(Str(b"x ="));
    c.end_text();

    // Horizontal fraction bar
    c.set_line_width(1.2);
    c.move_to(62.0, 48.0);
    c.line_to(228.0, 48.0);
    c.stroke();

    // Numerator: "-b +"
    c.begin_text();
    c.set_font(Name(b"F1"), 18.0);
    c.next_line(68.0, 56.0);
    c.show(Str(b"-b +"));
    c.end_text();

    // Vector radical sign covering "b^2 - 4ac"
    c.set_line_width(1.2);
    c.move_to(110.0, 62.0);
    c.line_to(114.0, 54.0);
    c.line_to(122.0, 78.0);
    c.line_to(222.0, 78.0);
    c.stroke();

    // Inside radical: "b"
    c.begin_text();
    c.set_font(Name(b"F1"), 18.0);
    c.next_line(126.0, 56.0);
    c.show(Str(b"b"));
    c.end_text();

    // Superscript "2"
    c.begin_text();
    c.set_font(Name(b"F1"), 11.5);
    c.next_line(136.0, 64.0);
    c.show(Str(b"2"));
    c.end_text();

    // "- 4ac"
    c.begin_text();
    c.set_font(Name(b"F1"), 18.0);
    c.next_line(146.0, 56.0);
    c.show(Str(b"- 4ac"));
    c.end_text();

    // Denominator: "2a"
    c.begin_text();
    c.set_font(Name(b"F1"), 18.0);
    c.next_line(134.0, 26.0);
    c.show(Str(b"2a"));
    c.end_text();

    pdf.stream(content_id, &c.finish());
    pdf.finish()
}

#[test]
#[ignore = "requires forensic-pdf setup --tiny --formula"]
fn pix2text_mfr_decodes_real_typeset_quadratic_formula_to_latex() {
    let pdf_bytes = build_visual_quadratic_formula_pdf();
    let unpacker = pdf_forensics::PdfForensicUnpacker::from_bytes(pdf_bytes)
        .expect("open quadratic formula PDF");
    let (rendered, _eff_dpi) = unpacker
        .render_page_rgb_adaptive(0, 220.0, 4_000_000, 4096)
        .expect("render quadratic formula PDF via Hayro");

    let root = neural_tribunal::default_cache_dir();
    let mut ocr = neural_tribunal::ppocr_v6::PageOcr::load(&root, 2, true).unwrap();
    assert!(ocr.has_formula_model(), "Pix2Text-MFR-1.5 must be loaded");
    let pred = ocr.recognize_formula(&rendered).unwrap().unwrap();
    println!(
        "Pix2Text-MFR-1.5 live output (prob={:.3}, tokens={}): {}",
        pred.mean_prob, pred.token_count, pred.latex
    );
    assert!(pred.latex.contains("\\frac"), "expected \\frac in {}", pred.latex);
    assert!(pred.latex.contains("\\sqrt"), "expected \\sqrt in {}", pred.latex);
    assert!(pred.latex.contains("2a") || pred.latex.contains("2 a"), "expected denominator 2a in {}", pred.latex);
}
