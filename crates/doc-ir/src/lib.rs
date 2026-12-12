use petgraph::graph::{DiGraph, NodeIndex};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Normalized bounding box in [0.0, 1.0] page coordinates (top-left origin).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBoxNorm {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl BBoxNorm {
    pub fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self {
            x0: x0.clamp(0.0, 1.0),
            y0: y0.clamp(0.0, 1.0),
            x1: x1.clamp(0.0, 1.0),
            y1: y1.clamp(0.0, 1.0),
        }
    }

    pub fn width(&self) -> f32 {
        (self.x1 - self.x0).max(0.0)
    }

    pub fn height(&self) -> f32 {
        (self.y1 - self.y0).max(0.0)
    }

    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }

    pub fn iou(&self, other: &Self) -> f32 {
        let ix0 = self.x0.max(other.x0);
        let iy0 = self.y0.max(other.y0);
        let ix1 = self.x1.min(other.x1);
        let iy1 = self.y1.min(other.y1);
        let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
        let union = self.area() + other.area() - inter;
        if union <= 1e-8 {
            0.0
        } else {
            inter / union
        }
    }

    pub fn union(&self, other: &Self) -> Self {
        Self::new(
            self.x0.min(other.x0),
            self.y0.min(other.y0),
            self.x1.max(other.x1),
            self.y1.max(other.y1),
        )
    }

    pub fn to_pixel_rect(&self, img_w: u32, img_h: u32) -> (u32, u32, u32, u32) {
        let x0 = (self.x0 * img_w as f32).floor().clamp(0.0, img_w.saturating_sub(1) as f32) as u32;
        let y0 = (self.y0 * img_h as f32).floor().clamp(0.0, img_h.saturating_sub(1) as f32) as u32;
        let x1 = (self.x1 * img_w as f32).ceil().clamp((x0 + 1).min(img_w) as f32, img_w as f32) as u32;
        let y1 = (self.y1 * img_h as f32).ceil().clamp((y0 + 1).min(img_h) as f32, img_h as f32) as u32;
        (x0, y0, x1.saturating_sub(x0).max(1), y1.saturating_sub(y0).max(1))
    }
}

/// PDF forensic species classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PdfSpecies {
    /// A. MRC layered scan (1-bit foreground mask + low-res background/foreground layers)
    MrcLayered,
    /// B. JBIG2 symbol-dictionary encoded scan
    Jbig2Scan,
    /// C. Logically poisoned PDF (corrupted ToUnicode CMap, Type3 bitmaps, outlined vector paths)
    PoisonedLogic,
    /// D. Severe raster image scan (stamps, warp, shadows, noise)
    SevereRasterScan,
    /// Clean native text PDF (fallback)
    NativeText,
}

/// Strongly typed forensic span content.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data")]
pub enum SpanContent {
    Text(String),
    LatexMath(String),
    TableCell {
        table_id: usize,
        row: usize,
        col: usize,
        rowspan: usize,
        colspan: usize,
        text: String,
    },
    Unreadable {
        reason: String,
        crop_artifact_path: Option<String>,
    },
}

impl SpanContent {
    pub fn as_plain_text(&self) -> String {
        match self {
            SpanContent::Text(s) => s.clone(),
            SpanContent::LatexMath(m) => format!("$${}$$", m),
            SpanContent::TableCell { text, .. } => text.clone(),
            SpanContent::Unreadable { reason, .. } => format!("[UNREADABLE: {}]", reason),
        }
    }
}

/// How this span was extracted or resolved.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExtractionPath {
    MrcMaskDirect,
    Jbig2SymbolArcheology,
    VectorOutlineHighResRaster,
    PoisonedCmapVisualRecovery,
    DualTribunalConsensus,
    ActiveFoveationRescan,
    CounterfactualReDecode,
    RenderResidualCorrected,
    LuckyImagingPrototype,
    HonestAbstention,
}

/// Epistemic audit state of each span (Zero Silent Hallucination contract).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AuditStatus {
    Verified,
    ConsensusAccepted,
    CorrectedByResidualLoop,
    NeedsHumanReview,
}

/// Core auditable AST unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForensicSpan {
    pub id: String,
    pub content: SpanContent,
    pub page_index: usize,
    pub bbox_norm: BBoxNorm,
    pub extraction_path: ExtractionPath,
    pub consensus_entropy: f32,
    pub visual_grounding_delta: f32,
    pub render_residual_score: f32,
    pub audit_status: AuditStatus,
    pub model_a_candidate: Option<String>,
    pub model_b_candidate: Option<String>,
    pub retry_rounds: u8,
    pub evidence_crop_path: Option<String>,
}

/// Per-page telemetry & forensic summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PageAuditSummary {
    pub page_index: usize,
    pub species: PdfSpecies,
    pub width_px: u32,
    pub height_px: u32,
    pub elapsed_ms: u64,
    pub verified_spans: usize,
    pub needs_review_spans: usize,
    pub mean_consensus_entropy: f32,
    pub mean_render_residual: f32,
    pub physical_view_paths: HashMap<String, String>,
    pub residual_heatmap_path: Option<String>,
}

/// Edge types for cross-page stitching graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StitchRelation {
    ReadingOrderNext,
    CrossPageParagraphContinue,
    CrossPageTableContinue,
    GlyphPrototypeShared,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StitchEdgeRecord {
    pub from_span_id: String,
    pub to_span_id: String,
    pub relation: StitchRelation,
    pub confidence: f32,
}

/// Complete auditable document AST.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForensicDocument {
    pub document_id: String,
    pub source_path: String,
    pub pages: Vec<PageAuditSummary>,
    pub spans: Vec<ForensicSpan>,
    pub stitch_edges: Vec<StitchEdgeRecord>,
}

impl ForensicDocument {
    pub fn new(document_id: impl Into<String>, source_path: impl Into<String>) -> Self {
        Self {
            document_id: document_id.into(),
            source_path: source_path.into(),
            pages: Vec::new(),
            spans: Vec::new(),
            stitch_edges: Vec::new(),
        }
    }

    /// Build a `petgraph::DiGraph` representing reading order and cross-page paragraph/table continuations,
    /// and populate `self.stitch_edges`.
    pub fn build_stitch_graph(&mut self) -> DiGraph<usize, StitchRelation> {
        let mut graph = DiGraph::<usize, StitchRelation>::new();
        let mut node_map: Vec<NodeIndex> = Vec::with_capacity(self.spans.len());
        for i in 0..self.spans.len() {
            node_map.push(graph.add_node(i));
        }

        // Group span indices by page and sort top-to-bottom, left-to-right.
        let mut by_page: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, s) in self.spans.iter().enumerate() {
            by_page.entry(s.page_index).or_default().push(i);
        }

        let mut page_keys: Vec<usize> = by_page.keys().copied().collect();
        page_keys.sort_unstable();

        self.stitch_edges.clear();

        for &p in &page_keys {
            if let Some(list) = by_page.get_mut(&p) {
                list.sort_by(|&a, &b| {
                    let sa = &self.spans[a];
                    let sb = &self.spans[b];
                    let y_cmp = sa.bbox_norm.y0.total_cmp(&sb.bbox_norm.y0);
                    if (sa.bbox_norm.y0 - sb.bbox_norm.y0).abs() < 0.015 {
                        sa.bbox_norm.x0.total_cmp(&sb.bbox_norm.x0)
                    } else {
                        y_cmp
                    }
                });

                for win in list.windows(2) {
                    let u = win[0];
                    let v = win[1];
                    graph.add_edge(node_map[u], node_map[v], StitchRelation::ReadingOrderNext);
                    self.stitch_edges.push(StitchEdgeRecord {
                        from_span_id: self.spans[u].id.clone(),
                        to_span_id: self.spans[v].id.clone(),
                        relation: StitchRelation::ReadingOrderNext,
                        confidence: 1.0,
                    });
                }
            }
        }

        // Cross-page paragraph and table continuation stitching.
        for pair in page_keys.windows(2) {
            let p_curr = pair[0];
            let p_next = pair[1];
            let Some(curr_list) = by_page.get(&p_curr) else {
                continue;
            };
            let Some(next_list) = by_page.get(&p_next) else {
                continue;
            };
            if let (Some(&last_idx), Some(&first_idx)) = (curr_list.last(), next_list.first()) {
                let last_span = &self.spans[last_idx];
                let first_span = &self.spans[first_idx];

                match (&last_span.content, &first_span.content) {
                    (SpanContent::Text(t1), SpanContent::Text(t2)) => {
                        let trimmed1 = t1.trim_end();
                        let trimmed2 = t2.trim_start();
                        let ends_terminal = trimmed1.ends_with('.')
                            || trimmed1.ends_with('!')
                            || trimmed1.ends_with('?')
                            || trimmed1.ends_with('。')
                            || trimmed1.ends_with('：');
                        let starts_continuation = trimmed2
                            .chars()
                            .next()
                            .map(|c| c.is_lowercase() || trimmed1.ends_with('-'))
                            .unwrap_or(false);
                        if !ends_terminal && (starts_continuation || last_span.bbox_norm.y1 > 0.72) {
                            graph.add_edge(
                                node_map[last_idx],
                                node_map[first_idx],
                                StitchRelation::CrossPageParagraphContinue,
                            );
                            self.stitch_edges.push(StitchEdgeRecord {
                                from_span_id: last_span.id.clone(),
                                to_span_id: first_span.id.clone(),
                                relation: StitchRelation::CrossPageParagraphContinue,
                                confidence: if starts_continuation { 0.94 } else { 0.78 },
                            });
                        }
                    }
                    (
                        SpanContent::TableCell { col: c1, .. },
                        SpanContent::TableCell { col: c2, .. },
                    ) if c1 == c2 => {
                        graph.add_edge(
                            node_map[last_idx],
                            node_map[first_idx],
                            StitchRelation::CrossPageTableContinue,
                        );
                        self.stitch_edges.push(StitchEdgeRecord {
                            from_span_id: last_span.id.clone(),
                            to_span_id: first_span.id.clone(),
                            relation: StitchRelation::CrossPageTableContinue,
                            confidence: 0.90,
                        });
                    }
                    _ => {}
                }
            }
        }

        graph
    }

    /// Lossless JSON export.
    pub fn to_audit_json(&self) -> anyhow::Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Export clean Markdown, preserving tables, LaTeX math, stitched paragraphs, and explicit human-review callouts.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("# Forensic Document: {}\n\n", self.document_id));

        let mut stitched_from: HashMap<&str, &str> = HashMap::new();
        for edge in &self.stitch_edges {
            if edge.relation == StitchRelation::CrossPageParagraphContinue {
                stitched_from.insert(edge.to_span_id.as_str(), edge.from_span_id.as_str());
            }
        }

        let mut by_page: HashMap<usize, Vec<&ForensicSpan>> = HashMap::new();
        for span in &self.spans {
            by_page.entry(span.page_index).or_default().push(span);
        }
        let mut page_nums: Vec<usize> = by_page.keys().copied().collect();
        page_nums.sort_unstable();

        for page_idx in page_nums {
            let spans = &by_page[&page_idx];
            let starts_with_continuation = spans
                .first()
                .map(|s| stitched_from.contains_key(s.id.as_str()))
                .unwrap_or(false);
            if !starts_with_continuation {
                out.push_str(&format!("## Page {}\n\n", page_idx + 1));
            }

            // Collect tables by table_id on this page
            let mut rendered_tables: Vec<usize> = Vec::new();
            for (span_pos, span) in spans.iter().enumerate() {
                match &span.content {
                    SpanContent::Text(t) => {
                        let flag = if span.audit_status == AuditStatus::NeedsHumanReview {
                            " <!-- NEEDS_HUMAN_REVIEW -->"
                        } else {
                            ""
                        };
                        if stitched_from.contains_key(span.id.as_str()) {
                            while out.ends_with('\n') {
                                out.pop();
                            }
                            if out.ends_with('-') {
                                out.pop();
                                out.push_str(&format!("{}{}\n\n", t.trim_start(), flag));
                            } else {
                                out.push_str(&format!(" {}{}\n\n", t.trim_start(), flag));
                            }
                            if span_pos == 0 {
                                out.push_str(&format!("## Page {} (continued)\n\n", page_idx + 1));
                            }
                        } else {
                            out.push_str(&format!("{}{}\n\n", t, flag));
                        }
                    }
                    SpanContent::LatexMath(m) => {
                        out.push_str(&format!("$$\n{}\n$$\n\n", m));
                    }
                    SpanContent::TableCell { table_id, .. } => {
                        if !rendered_tables.contains(table_id) {
                            rendered_tables.push(*table_id);
                            let cells: Vec<&ForensicSpan> = spans
                                .iter()
                                .copied()
                                .filter(|s| {
                                    matches!(
                                        s.content,
                                        SpanContent::TableCell { table_id: tid, .. } if tid == *table_id
                                    )
                                })
                                .collect();
                            out.push_str(&render_markdown_table(&cells));
                            out.push('\n');
                        }
                    }
                    SpanContent::Unreadable {
                        reason,
                        crop_artifact_path,
                    } => {
                        let crop_note = crop_artifact_path
                            .as_deref()
                            .map(|p| format!(" (crop: `{}`)", p))
                            .unwrap_or_default();
                        out.push_str(&format!(
                            "> **[NEEDS HUMAN REVIEW — UNREADABLE]** `{}` bbox=({:.3},{:.3},{:.3},{:.3}): {}{}\n\n",
                            span.id,
                            span.bbox_norm.x0,
                            span.bbox_norm.y0,
                            span.bbox_norm.x1,
                            span.bbox_norm.y1,
                            reason,
                            crop_note
                        ));
                    }
                }
            }
        }
        out
    }

    /// Export self-contained auditable HTML report.
    pub fn to_audit_html(&self) -> String {
        let mut html = String::new();
        html.push_str("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">");
        html.push_str(&format!(
            "<title>Forensic Audit — {}</title>",
            escape_html(&self.document_id)
        ));
        html.push_str(
            "<style>body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#111;background:#fafafa}\
            .span{border-left:4px solid #16a34a;background:#fff;padding:.75rem 1rem;margin:.6rem 0;border-radius:4px;box-shadow:0 1px 2px rgba(0,0,0,.06)}\
            .review{border-left-color:#dc2626;background:#fef2f2}\
            .meta{font-size:.8rem;color:#555;font-family:monospace;margin-top:.35rem}\
            table{border-collapse:collapse;width:100%;margin:.75rem 0}th,td{border:1px solid #d4d4d8;padding:.4rem .6rem;text-align:left}</style></head><body>",
        );
        html.push_str(&format!(
            "<h1>Forensic Audit Report: {}</h1><p>Source: <code>{}</code></p>",
            escape_html(&self.document_id),
            escape_html(&self.source_path)
        ));

        for span in &self.spans {
            let review_cls = if span.audit_status == AuditStatus::NeedsHumanReview {
                "span review"
            } else {
                "span"
            };
            html.push_str(&format!("<div class=\"{}\">", review_cls));
            html.push_str(&format!(
                "<div>{}</div>",
                escape_html(&span.content.as_plain_text())
            ));
            html.push_str(&format!(
                "<div class=\"meta\">id={} | page={} | status={:?} | path={:?} | H={:.3} | dV={:.3} | res={:.3} | bbox=[{:.3},{:.3},{:.3},{:.3}]</div>",
                escape_html(&span.id),
                span.page_index + 1,
                span.audit_status,
                span.extraction_path,
                span.consensus_entropy,
                span.visual_grounding_delta,
                span.render_residual_score,
                span.bbox_norm.x0,
                span.bbox_norm.y0,
                span.bbox_norm.x1,
                span.bbox_norm.y1,
            ));
            html.push_str("</div>");
        }
        html.push_str("</body></html>");
        html
    }
}

fn render_markdown_table(cells: &[&ForensicSpan]) -> String {
    let mut max_r = 0usize;
    let mut max_c = 0usize;
    for s in cells {
        if let SpanContent::TableCell {
            row,
            col,
            rowspan,
            colspan,
            ..
        } = &s.content
        {
            max_r = max_r.max(*row + (*rowspan).max(1));
            max_c = max_c.max(*col + (*colspan).max(1));
        }
    }
    if max_r == 0 || max_c == 0 {
        return String::new();
    }
    let mut grid = vec![vec![String::new(); max_c]; max_r];
    for s in cells {
        if let SpanContent::TableCell {
            row, col, text, ..
        } = &s.content
        {
            if *row < max_r && *col < max_c {
                grid[*row][*col] = text.replace('|', "\\|");
            }
        }
    }
    let mut md = String::new();
    for (r_idx, row) in grid.iter().enumerate() {
        md.push('|');
        for cell in row {
            md.push_str(&format!(" {} |", cell));
        }
        md.push('\n');
        if r_idx == 0 {
            md.push('|');
            for _ in 0..max_c {
                md.push_str(" --- |");
            }
            md.push('\n');
        }
    }
    md
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_cross_page_stitching() {
        let mut doc = ForensicDocument::new("test-doc", "sample.pdf");
        doc.spans.push(ForensicSpan {
            id: "p0_s0".into(),
            content: SpanContent::Text("The forensic reconstruction engine detects hypo-".into()),
            page_index: 0,
            bbox_norm: BBoxNorm::new(0.1, 0.85, 0.9, 0.92),
            extraction_path: ExtractionPath::DualTribunalConsensus,
            consensus_entropy: 0.04,
            visual_grounding_delta: 0.82,
            render_residual_score: 0.05,
            audit_status: AuditStatus::Verified,
            model_a_candidate: None,
            model_b_candidate: None,
            retry_rounds: 0,
            evidence_crop_path: None,
        });
        doc.spans.push(ForensicSpan {
            id: "p1_s0".into(),
            content: SpanContent::Text("thetical hallucinations via counterfactuals.".into()),
            page_index: 1,
            bbox_norm: BBoxNorm::new(0.1, 0.08, 0.9, 0.14),
            extraction_path: ExtractionPath::CounterfactualReDecode,
            consensus_entropy: 0.09,
            visual_grounding_delta: 0.77,
            render_residual_score: 0.07,
            audit_status: AuditStatus::Verified,
            model_a_candidate: None,
            model_b_candidate: None,
            retry_rounds: 1,
            evidence_crop_path: None,
        });
        doc.spans.push(ForensicSpan {
            id: "p1_s1".into(),
            content: SpanContent::Unreadable {
                reason: "Heavy ink blot residual 0.64 > 0.25".into(),
                crop_artifact_path: Some("crops/p1_s1.png".into()),
            },
            page_index: 1,
            bbox_norm: BBoxNorm::new(0.2, 0.4, 0.5, 0.46),
            extraction_path: ExtractionPath::HonestAbstention,
            consensus_entropy: 0.91,
            visual_grounding_delta: 0.02,
            render_residual_score: 0.64,
            audit_status: AuditStatus::NeedsHumanReview,
            model_a_candidate: None,
            model_b_candidate: None,
            retry_rounds: 3,
            evidence_crop_path: Some("crops/p1_s1.png".into()),
        });

        let g = doc.build_stitch_graph();
        assert_eq!(g.node_count(), 3);
        assert!(doc
            .stitch_edges
            .iter()
            .any(|e| e.relation == StitchRelation::CrossPageParagraphContinue));

        let json = doc.to_audit_json().unwrap();
        let parsed: ForensicDocument = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, doc);

        let md = doc.to_markdown();
        assert!(md.contains("hypothetical hallucinations"));
        assert!(md.contains("NEEDS HUMAN REVIEW"));

        let html = doc.to_audit_html();
        assert!(html.contains("Forensic Audit Report"));
        assert!(html.contains("NeedsHumanReview"));
    }
}
