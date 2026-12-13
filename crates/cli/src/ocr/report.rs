//! Incremental exports. Publish an entire directory only after every page succeeds.
//!
//! Emits:
//! - `document.md`: Clean semantic Markdown (headings, de-hyphenated joined paragraphs,
//!   HTML `<table>` blocks with exact colspan/rowspan, `$$...$$` display math, and
//!   filtered headers/footers/page numbers/margin stamps — ZERO 4-space code indentation
//!   and ZERO inline `[REVIEW]` text pollution).
//! - `document.txt`: Plain linear text with `[REVIEW]` markers for rapid grep/triage.
//! - `audit.json`: Complete machine-readable per-page / per-line / per-table forensic audit.
//! - `review.html`: Interactive human-in-the-loop review workbench with evidence crops.

use super::layout_roles::LineRole;
use super::{Line, Options, Page};
use anyhow::{ensure, Result};
use image::RgbImage;
use serde_json::json;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use tempfile::TempDir;

pub(super) struct Report {
    audit: BufWriter<File>,
    txt: BufWriter<File>,
    md: BufWriter<File>,
    html: BufWriter<File>,
    temp: TempDir,
    dest: PathBuf,
    keep_headers: bool,
}

fn escape(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

impl Report {
    pub fn new(root: &Path, id: &str, hash: &str, opts: &Options) -> Result<Self> {
        let dest = root.join(id);
        ensure!(!dest.try_exists()?, "output exists: {}", dest.display());
        fs::create_dir_all(root)?;
        let temp = tempfile::Builder::new().prefix(".ocr-").tempdir_in(root)?;
        fs::create_dir(temp.path().join("evidence"))?;
        let open = |name| File::create(temp.path().join(name)).map(BufWriter::new);
        let mut audit = open("audit.json")?;
        let mut html = open("review.html")?;
        let txt = open("document.txt")?;
        let md = open("document.md")?;
        let model = if opts.tiny {
            "PP-OCRv6_tiny"
        } else {
            "PP-OCRv6_small"
        };
        let meta = json!({"schema": "forensic-pdf/ocr-1","model":model,"ort":"1.31.0",
            "engine":env!("CARGO_PKG_VERSION"),"id":id,"source_sha256":hash,
            "pdf_dpi":opts.dpi,"review_below":opts.review_below,"diffusion_retries":opts.diffusion_retries});
        let mut header = meta.to_string();
        header.pop();
        writeln!(audit, "{header},\"pages\":[")?;
        write!(
            html,
            r#"<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'self' file:">
<title>{} · OCR 复核</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;max-width:960px;margin:auto;padding:2rem;color:#142f3c;background:#fafbfc;overflow-wrap:anywhere}}
h1{{line-height:1.2}} h2{{border-bottom:2px solid #203b45}} small{{color:#526579;font:13px/1.5 monospace}}
article{{margin:.4rem 0;padding:.55rem 1rem;background:white;border-left:3px solid #bccdd4}}
.flag{{background:#fff6e9;border-color:#ba5212}} .chrome{{opacity:.65;border-left-style:dashed}}
strong{{color:#9a4410}} img{{display:block;max-width:100%;margin:.65rem 0}}
table{{border-collapse:collapse;margin:.8rem 0;width:100%;background:white}} th,td{{border:1px solid #cbd5e1;padding:.35rem .6rem;text-align:left}}
th{{background:#f1f5f9}}
input:checked~section article:not(.flag){{display:none}} label{{cursor:pointer}}p{{margin:.4rem 0}}</style>
<small>FORENSIC PDF · {model}</small><h1>{}</h1>
<small>SHA-256 · {hash}</small><p>分数为模型输出。高分仍可能有错。橙色行需对照原件核验。</p>
<input id="filter" type="checkbox"><label for="filter">只看待复核内容</label>"#,
            escape(id),
            escape(id)
        )?;
        Ok(Self {
            audit,
            txt,
            md,
            html,
            temp,
            dest,
            keep_headers: opts.keep_headers,
        })
    }

    pub fn crop(&self, crop: &RgbImage, page: usize, index: usize) -> Result<String> {
        let name = format!("evidence/p{}-l{}.png", page + 1, index + 1);
        crop.save(self.temp.path().join(&name))?;
        Ok(name)
    }

    pub fn page(&mut self, page: &Page, image: &RgbImage) -> Result<()> {
        let p = page.page_index + 1;
        if p > 1 {
            writeln!(self.audit, ",")?;
            writeln!(self.txt, "\x0c")?;
            writeln!(self.md)?;
        }
        serde_json::to_writer(&mut self.audit, page)?;
        writeln!(
            self.html,
            "<section><h2>第 {p} 页 · 待复核 {} · {:.0} DPI · {}</h2>",
            page.review_count, page.effective_dpi, page.extraction_mode
        )?;

        if page.no_text_detected {
            let name = format!("evidence/p{p}.png");
            image.save(self.temp.path().join(&name))?;
            writeln!(
                self.html,
                r#"<article class="flag"><strong>未识别到文字，请核验原页</strong><img src="{name}" alt="原页"></article>"#
            )?;
            writeln!(self.txt, "[REVIEW: NO TEXT DETECTED]")?;
        }

        // Write clean semantic Markdown (headings, merged de-hyphenated paragraphs, HTML tables, LaTeX math)
        let md_body = render_page_markdown(page, self.keep_headers);
        if !md_body.is_empty() {
            writeln!(self.md, "{md_body}")?;
        }

        // Render reconstructed tables in review.html for visual auditing
        for tbl in &page.tables {
            writeln!(self.html, "{}", tbl.html)?;
        }

        for (i, line) in page.lines.iter().enumerate() {
            let value = if line.text.is_empty() {
                "[UNREADABLE]"
            } else {
                line.text.as_str()
            };
            let flag = if line.needs_review { "[REVIEW] " } else { "" };
            writeln!(self.txt, "{flag}{value}")?;

            let mut class = if line.needs_review { "flag" } else { "ok" }.to_string();
            if line.role.is_chrome() {
                class.push_str(" chrome");
            }
            writeln!(
                self.html,
                r#"<article class="{class}"><small>{p}.{} · {:.1}% · {:?}</small> <strong>{flag}</strong><p>{}</p>"#,
                i + 1,
                line.confidence * 100.,
                line.role,
                escape(value)
            )?;
            if let Some(path) = &line.evidence_crop {
                writeln!(
                    self.html,
                    r#"<img loading="lazy" src="{path}" alt="原图裁切">"#
                )?;
            }
            if let Some(alt) = &line.diffusion_candidate {
                writeln!(
                    self.html,
                    "<small>扩散去噪后 {:.1}% · {}</small>",
                    alt.confidence * 100.,
                    escape(&alt.text)
                )?;
            }
            writeln!(self.html, "</article>")?;
        }
        writeln!(self.html, "</section>")?;
        Ok(())
    }

    pub fn commit(mut self, reviews: usize) -> Result<PathBuf> {
        writeln!(self.audit, "],\"review_count\":{reviews}}}")?;
        writeln!(self.html, "<footer>共 {reviews} 项待复核</footer></html>")?;
        for mut file in [self.audit, self.txt, self.md, self.html] {
            file.flush()?;
        }
        fs::rename(self.temp.path(), &self.dest)?;
        Ok(self.dest)
    }
}

/// Render a page into clean semantic Markdown:
/// - No 4-space code block indentation
/// - No inline `[REVIEW]` pollution
/// - Running headers, footers, page numbers, and vertical margin stamps omitted by default
/// - Reconstructed tables emitted as semantic HTML `<table>` at their vertical reading position
/// - Display equations emitted as `$$\n...\n$$`
/// - Same-row fragments joined cleanly and wrapped body lines merged with smart de-hyphenation
pub(super) fn render_page_markdown(page: &Page, keep_headers: bool) -> String {
    let mut blocks: Vec<String> = Vec::new();
    let mut emitted_table = vec![false; page.tables.len()];

    // Median body line height for paragraph break threshold
    let mut heights: Vec<f32> = page
        .lines
        .iter()
        .filter(|l| l.role == LineRole::Body && !l.text.trim().is_empty())
        .map(|l| l.bbox_norm.height())
        .collect();
    heights.sort_by(|a, b| a.total_cmp(b));
    let med_h = if heights.is_empty() {
        0.018
    } else {
        heights[heights.len() / 2].clamp(0.008, 0.045)
    };

    let mut cur_para = String::new();
    let mut prev_body: Option<&Line> = None;

    let flush_para = |para: &mut String, prev: &mut Option<&Line>, out: &mut Vec<String>| {
        let trimmed = para.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
        para.clear();
        *prev = None;
    };

    for line in &page.lines {
        let txt = line.text.trim();

        // When we encounter the first consumed line of a table (or reach its y0), emit the HTML table once
        if line.role == LineRole::TableCell {
            if let Some(tid) = line.table_id {
                if tid < emitted_table.len() && !emitted_table[tid] {
                    flush_para(&mut cur_para, &mut prev_body, &mut blocks);
                    blocks.push(page.tables[tid].html.clone());
                    emitted_table[tid] = true;
                }
            }
            continue;
        }

        if txt.is_empty() {
            continue;
        }
        if !keep_headers && line.role.is_chrome() {
            continue;
        }

        // Emit any table whose top edge precedes this body block if not yet emitted
        for (tid, tbl) in page.tables.iter().enumerate() {
            if !emitted_table[tid] && tbl.bbox_norm.y1 <= line.bbox_norm.y0 + 0.005 {
                flush_para(&mut cur_para, &mut prev_body, &mut blocks);
                blocks.push(tbl.html.clone());
                emitted_table[tid] = true;
            }
        }

        match line.role {
            LineRole::Heading => {
                flush_para(&mut cur_para, &mut prev_body, &mut blocks);
                let level = if line.bbox_norm.height() >= med_h * 1.85 {
                    "#"
                } else {
                    "##"
                };
                blocks.push(format!("{level} {txt}"));
            }
            LineRole::DisplayMath => {
                flush_para(&mut cur_para, &mut prev_body, &mut blocks);
                let clean = strip_outer_math_delims(txt);
                if !clean.is_empty() {
                    blocks.push(format!("$$\n{clean}\n$$"));
                }
            }
            LineRole::Body
            | LineRole::Header
            | LineRole::Footer
            | LineRole::PageNumber
            | LineRole::MarginStamp => {
                if let Some(prev) = prev_body {
                    let prev_cy = (prev.bbox_norm.y0 + prev.bbox_norm.y1) * 0.5;
                    let cur_cy = (line.bbox_norm.y0 + line.bbox_norm.y1) * 0.5;
                    let min_h = prev.bbox_norm.height().min(line.bbox_norm.height()).max(0.006);
                    let same_row = (cur_cy - prev_cy).abs() <= min_h * 0.48
                        && line.bbox_norm.x0 >= prev.bbox_norm.x1 - 0.015;
                    let y_gap = line.bbox_norm.y0 - prev.bbox_norm.y1;
                    // Column jump (going back up the page or jumping far horizontally) starts a new paragraph
                    let col_jump = line.bbox_norm.y0 + min_h * 0.6 < prev.bbox_norm.y0
                        || (line.bbox_norm.x0 - prev.bbox_norm.x0).abs() > 0.22;
                    let starts_list = starts_list_item(txt);
                    let indented_new_para = !same_row
                        && (line.bbox_norm.x0 - prev.bbox_norm.x0) > 0.016
                        && prev.text.trim_end().ends_with(['.', '!', '?', ':', '。', '！', '？']);

                    if same_row {
                        append_joined(&mut cur_para, txt, false);
                    } else if col_jump || y_gap > (med_h * 1.45).max(0.022) || starts_list || indented_new_para {
                        flush_para(&mut cur_para, &mut prev_body, &mut blocks);
                        cur_para.push_str(txt);
                    } else {
                        append_joined(&mut cur_para, txt, true);
                    }
                } else {
                    cur_para.push_str(txt);
                }
                prev_body = Some(line);
            }
            LineRole::TableCell => {}
        }
    }

    flush_para(&mut cur_para, &mut prev_body, &mut blocks);

    // Emit any remaining tables at page bottom
    for (tid, tbl) in page.tables.iter().enumerate() {
        if !emitted_table[tid] {
            blocks.push(tbl.html.clone());
        }
    }

    blocks.join("\n\n")
}

/// Join `next` onto `dst`, removing soft end-of-line hyphenation on wrapped alphabetic words
/// (e.g. `repre-` + `sentation` -> `representation`) and omitting spaces between CJK ideographs.
fn append_joined(dst: &mut String, next: &str, allow_dehyphenate: bool) {
    if dst.is_empty() {
        dst.push_str(next);
        return;
    }
    if allow_dehyphenate && (dst.ends_with('-') || dst.ends_with('\u{00AD}')) {
        let without_hyph = dst.trim_end_matches(['-', '\u{00AD}']);
        let prev_alpha = without_hyph
            .chars()
            .last()
            .is_some_and(|c| c.is_ascii_alphabetic());
        let next_lower = next
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase());
        if prev_alpha && next_lower {
            dst.pop();
            dst.push_str(next);
            return;
        }
    }
    let last_cjk = dst.chars().last().is_some_and(is_cjk);
    let next_cjk = next.chars().next().is_some_and(is_cjk);
    if !(last_cjk && next_cjk) {
        dst.push(' ');
    }
    dst.push_str(next);
}

fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x3000..=0x303F | 0xFF00..=0xFFEF
    )
}

fn starts_list_item(s: &str) -> bool {
    let t = s.trim_start();
    if t.starts_with("• ") || t.starts_with("- ") || t.starts_with("* ") || t.starts_with("▪ ") {
        return true;
    }
    // Numbered list: `1. `, `2) `, `(a) `
    let bytes = t.as_bytes();
    if bytes.len() >= 3 && bytes[0].is_ascii_digit() && matches!(bytes[1], b'.' | b')') && bytes[2] == b' ' {
        return true;
    }
    false
}

fn strip_outer_math_delims(s: &str) -> &str {
    let t = s.trim();
    if let Some(inner) = t.strip_prefix("$$").and_then(|v| v.strip_suffix("$$")) {
        return inner.trim();
    }
    if let Some(inner) = t.strip_prefix("\\[").and_then(|v| v.strip_suffix("\\]")) {
        return inner.trim();
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    use doc_ir::BBoxNorm;

    fn mk_line(text: &str, bbox: BBoxNorm, role: LineRole, needs_review: bool) -> Line {
        Line {
            text: text.to_string(),
            bbox_norm: bbox,
            angle_deg: 0.0,
            detection_score: 0.95,
            confidence: if needs_review { 0.72 } else { 0.98 },
            weakest_token: 0.90,
            needs_review,
            role,
            table_id: None,
            evidence_crop: None,
            diffusion_candidate: None,
        }
    }

    #[test]
    fn emits_clean_markdown_without_code_indent_or_review_pollution() {
        let page = Page {
            page_index: 0,
            width_px: 1000,
            height_px: 1400,
            effective_dpi: 150.0,
            extraction_mode: "native_pdf",
            elapsed_ms: 10,
            review_count: 1,
            no_text_detected: false,
            column_split_x: None,
            tables: Vec::new(),
            lines: vec![
                mk_line("Journal Running Header", BBoxNorm::new(0.1, 0.03, 0.5, 0.05), LineRole::Header, false),
                mk_line("1 Introduction", BBoxNorm::new(0.1, 0.10, 0.4, 0.14), LineRole::Heading, false),
                mk_line("This is a hyphen-", BBoxNorm::new(0.1, 0.18, 0.8, 0.20), LineRole::Body, true),
                mk_line("ated paragraph line.", BBoxNorm::new(0.1, 0.21, 0.6, 0.23), LineRole::Body, false),
                mk_line("E = mc^{2}", BBoxNorm::new(0.3, 0.30, 0.6, 0.33), LineRole::DisplayMath, false),
                mk_line("- 12 -", BBoxNorm::new(0.45, 0.94, 0.55, 0.96), LineRole::PageNumber, false),
            ],
        };
        let md = render_page_markdown(&page, false);
        assert!(!md.contains("    "), "must NOT emit 4-space code blocks: {md}");
        assert!(!md.contains("[REVIEW]"), "must NOT pollute Markdown with [REVIEW]: {md}");
        assert!(!md.contains("Journal Running Header"), "must filter header by default");
        assert!(!md.contains("- 12 -"), "must filter page number by default");
        assert!(md.contains("# 1 Introduction"), "got: {md}");
        assert!(md.contains("This is a hyphenated paragraph line."));
        assert!(md.contains("$$\nE = mc^{2}\n$$"));
    }
}
