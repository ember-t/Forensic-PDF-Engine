//! Incremental exports. Publish an entire directory only after every page succeeds.
use super::{Options, Page};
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
.flag{{background:#fff6e9;border-color:#ba5212}} strong{{color:#9a4410}} img{{display:block;max-width:100%;margin:.65rem 0}}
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
        }
        serde_json::to_writer(&mut self.audit, page)?;
        writeln!(
            self.html,
            "<section><h2>第 {p} 页 · 待复核 {}</h2>",
            page.review_count
        )?;
        writeln!(self.md, "## Page {p}\n")?;
        if page.no_text_detected {
            let name = format!("evidence/p{p}.png");
            image.save(self.temp.path().join(&name))?;
            writeln!(
                self.html,
                r#"<article class="flag"><strong>未识别到文字，请核验原页</strong><img src="{name}" alt="原页"></article>"#
            )?;
            writeln!(self.md, "> [REVIEW] No text detected\n")?;
            writeln!(self.txt, "[REVIEW: NO TEXT DETECTED]")?;
        }
        for (i, line) in page.lines.iter().enumerate() {
            let value = if line.text.is_empty() {
                "[UNREADABLE]"
            } else {
                line.text.as_str()
            };
            let flag = if line.needs_review { "[REVIEW] " } else { "" };
            writeln!(self.txt, "{flag}{value}")?;
            // Treat OCR as literal content in Markdown, including raw HTML and links.
            writeln!(self.md, "    {flag}{value}")?;
            let class = if line.needs_review { "flag" } else { "ok" };
            writeln!(
                self.html,
                r#"<article class="{class}"><small>{p}.{} · {:.1}%</small> <strong>{flag}</strong><p>{}</p>"#,
                i + 1,
                line.confidence * 100.,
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
        writeln!(self.md)?;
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
