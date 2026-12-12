use crate::evaluator::{compute_cer, levenshtein};
use crate::types::GroundTruthTable;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Official OmniDocBench v1.6 component & composite evaluation report (all scores scaled 0.0..=100.0).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniDocBenchScore {
    /// Text Edit Similarity: `(1 - NormalizedEditDist) * 100`.
    pub text_edit_similarity: f64,
    /// Table Tree-Edit-Distance-based Similarity (structure + content, Zhang-Shasha tree edit distance).
    pub table_teds: f64,
    /// Table Structure-only TEDS-S (HTML tag + rowspan/colspan tree similarity).
    pub table_teds_structure: f64,
    /// Mathematical Formula Character Detection Matching (CDM) F1 score in [0, 100].
    pub formula_cdm: f64,
    /// Reading Order Sequence Similarity `(1 - ReadingOrderEditDist) * 100`.
    pub reading_order_similarity: f64,
    /// Official OmniDocBench v1.5/v1.6 Composite Overall Score:
    /// `((1 - TextEdit) * 100 + TableTEDS + FormulaCDM) / 3.0`
    pub overall_score: f64,
}

impl OmniDocBenchScore {
    pub fn from_components(
        text_edit_similarity: f64,
        table_teds: f64,
        table_teds_structure: f64,
        formula_cdm: f64,
        reading_order_similarity: f64,
    ) -> Self {
        let overall = (text_edit_similarity + table_teds + formula_cdm) / 3.0;
        Self {
            text_edit_similarity,
            table_teds,
            table_teds_structure,
            formula_cdm,
            reading_order_similarity,
            overall_score: overall,
        }
    }
}

/// Text Edit Similarity in [0.0, 100.0] per OmniDocBench v1.6:
/// `(1.0 - edit_distance(ref, hyp) / max(len(ref), len(hyp))) * 100.0`.
pub fn compute_text_edit_similarity(reference: &str, hypothesis: &str) -> f64 {
    let r: Vec<char> = reference
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .collect();
    let h: Vec<char> = hypothesis
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .collect();
    let denom = r.len().max(h.len());
    if denom == 0 {
        return 100.0;
    }
    let dist = levenshtein(&r, &h) as f64;
    ((1.0 - dist / denom as f64).clamp(0.0, 1.0)) * 100.0
}

/// Ordered HTML table tree node for exact Zhang-Shasha Tree Edit Distance (TEDS & TEDS-S).
#[derive(Debug, Clone)]
struct TreeNode {
    label: String,
    text: String,
    children: Vec<TreeNode>,
}

impl TreeNode {
    fn size(&self) -> usize {
        1 + self.children.iter().map(TreeNode::size).sum::<usize>()
    }
}

/// Build an ordered HTML DOM tree `table -> tr -> td(rs, cs, text)` from cell tuples.
fn build_table_tree(
    num_rows: usize,
    cells: &[(usize, usize, usize, usize, String)],
    include_text: bool,
) -> TreeNode {
    let mut rows: Vec<Vec<&(usize, usize, usize, usize, String)>> = vec![Vec::new(); num_rows.max(1)];
    for cell in cells {
        let r = cell.0;
        if r >= rows.len() {
            rows.resize(r + 1, Vec::new());
        }
        rows[r].push(cell);
    }

    let mut tr_nodes = Vec::new();
    for mut row_cells in rows {
        row_cells.sort_by_key(|c| c.1);
        let td_nodes = row_cells
            .into_iter()
            .map(|(_, _, rs, cs, txt)| TreeNode {
                label: format!("td:r{}:c{}", rs, cs),
                text: if include_text {
                    txt.split_whitespace().collect::<Vec<_>>().join(" ")
                } else {
                    String::new()
                },
                children: Vec::new(),
            })
            .collect();
        tr_nodes.push(TreeNode {
            label: "tr".into(),
            text: String::new(),
            children: td_nodes,
        });
    }

    TreeNode {
        label: "table".into(),
        text: String::new(),
        children: tr_nodes,
    }
}

struct PostorderTree {
    labels: Vec<String>,
    texts: Vec<String>,
    lmd: Vec<usize>,       // leftmost leaf descendant index (1-based)
    keyroots: Vec<usize>,  // 1-based postorder indices of keyroots
}

fn postorder_index(root: &TreeNode) -> PostorderTree {
    let mut labels = Vec::new();
    let mut texts = Vec::new();
    let mut lmd = Vec::new();
    let mut is_keyroot = Vec::new();

    fn dfs(
        node: &TreeNode,
        is_first_child: bool,
        labels: &mut Vec<String>,
        texts: &mut Vec<String>,
        lmd: &mut Vec<usize>,
        is_keyroot: &mut Vec<bool>,
    ) -> usize {
        let mut leftmost = 0usize;
        for (idx, child) in node.children.iter().enumerate() {
            let child_lmd = dfs(child, idx == 0, labels, texts, lmd, is_keyroot);
            if idx == 0 {
                leftmost = child_lmd;
            }
        }
        let my_idx = labels.len() + 1; // 1-based
        if node.children.is_empty() {
            leftmost = my_idx;
        }
        labels.push(node.label.clone());
        texts.push(node.text.clone());
        lmd.push(leftmost);
        is_keyroot.push(!is_first_child);
        leftmost
    }

    dfs(root, false, &mut labels, &mut texts, &mut lmd, &mut is_keyroot);
    let keyroots = is_keyroot
        .iter()
        .enumerate()
        .filter_map(|(i, &kr)| if kr { Some(i + 1) } else { None })
        .collect();

    PostorderTree {
        labels,
        texts,
        lmd,
        keyroots,
    }
}

/// Exact Zhang-Shasha Ordered Tree Edit Distance between two table DOM trees.
fn zhang_shasha_ted(t1: &TreeNode, t2: &TreeNode, include_text: bool) -> f64 {
    let p1 = postorder_index(t1);
    let p2 = postorder_index(t2);
    let n1 = p1.labels.len();
    let n2 = p2.labels.len();

    let mut td = vec![vec![0.0f64; n2 + 1]; n1 + 1];

    let rename_cost = |i: usize, j: usize| -> f64 {
        let l1 = &p1.labels[i - 1];
        let l2 = &p2.labels[j - 1];
        if l1 != l2 {
            1.0
        } else if include_text && l1.starts_with("td:") {
            let s1 = &p1.texts[i - 1];
            let s2 = &p2.texts[j - 1];
            if s1 == s2 {
                0.0
            } else {
                compute_cer(s1, s2).clamp(0.0, 1.0)
            }
        } else {
            0.0
        }
    };

    for &i_kr in &p1.keyroots {
        for &j_kr in &p2.keyroots {
            let l1 = p1.lmd[i_kr - 1];
            let l2 = p2.lmd[j_kr - 1];
            let m = i_kr - l1 + 1;
            let n = j_kr - l2 + 1;
            let mut fd = vec![vec![0.0f64; n + 1]; m + 1];

            for di in 1..=m {
                fd[di][0] = fd[di - 1][0] + 1.0;
            }
            for dj in 1..=n {
                fd[0][dj] = fd[0][dj - 1] + 1.0;
            }

            for di in 1..=m {
                let i = l1 + di - 1;
                for dj in 1..=n {
                    let j = l2 + dj - 1;
                    let del = fd[di - 1][dj] + 1.0;
                    let ins = fd[di][dj - 1] + 1.0;
                    if p1.lmd[i - 1] == l1 && p2.lmd[j - 1] == l2 {
                        let sub = fd[di - 1][dj - 1] + rename_cost(i, j);
                        let v = del.min(ins).min(sub);
                        fd[di][dj] = v;
                        td[i][j] = v;
                    } else {
                        let p_i = p1.lmd[i - 1] - l1;
                        let p_j = p2.lmd[j - 1] - l2;
                        let sub = fd[p_i][p_j] + td[i][j];
                        fd[di][dj] = del.min(ins).min(sub);
                    }
                }
            }
        }
    }

    td[n1][n2]
}

/// Official OmniDocBench Table TEDS and Structure-Only TEDS-S (both scaled 0.0..=100.0)
/// computed via exact Zhang-Shasha Tree Edit Distance on HTML table trees.
pub fn compute_table_teds_tree(
    gt: &GroundTruthTable,
    pred_cells: &[(usize, usize, usize, usize, String)],
) -> (f64, f64) {
    let gt_tuples: Vec<(usize, usize, usize, usize, String)> = gt
        .cells
        .iter()
        .map(|c| (c.row, c.col, c.rowspan, c.colspan, c.text.clone()))
        .collect();

    let pred_rows = pred_cells
        .iter()
        .map(|c| c.0 + c.2)
        .max()
        .unwrap_or(0)
        .max(1);

    let gt_tree_full = build_table_tree(gt.num_rows, &gt_tuples, true);
    let pred_tree_full = build_table_tree(pred_rows, pred_cells, true);
    let max_nodes = gt_tree_full.size().max(pred_tree_full.size()).max(1) as f64;

    let dist_full = zhang_shasha_ted(&gt_tree_full, &pred_tree_full, true);
    let dist_struct = zhang_shasha_ted(&gt_tree_full, &pred_tree_full, false);

    let teds = ((1.0 - dist_full / max_nodes).clamp(0.0, 1.0)) * 100.0;
    let teds_s = ((1.0 - dist_struct / max_nodes).clamp(0.0, 1.0)) * 100.0;
    (teds, teds_s)
}

/// Canonicalize a LaTeX / mathematical formula into normalized atomic visual symbol tokens
/// for OmniDocBench Character Detection Matching (CDM).
pub fn tokenize_math_symbols(expr: &str) -> Vec<String> {
    let cleaned = expr
        .replace("$$", "")
        .replace('$', "")
        .replace("\\left", "")
        .replace("\\right", "")
        .replace("\\cdot", "*")
        .replace("\\times", "*")
        .replace('×', "*")
        .replace('−', "-");

    let chars: Vec<char> = cleaned.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() || ch == '{' || ch == '}' {
            i += 1;
            continue;
        }
        if ch == '\\' {
            let start = i;
            i += 1;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            let cmd: String = chars[start..i].iter().collect();
            if !cmd.is_empty() {
                tokens.push(cmd);
            }
        } else {
            tokens.push(ch.to_string());
            i += 1;
        }
    }
    tokens
}

/// OmniDocBench Formula CDM (Character Detection Matching) F1 score in [0.0, 100.0].
/// Evaluates both visual symbol presence (bipartite multiset recall/precision) and structural
/// order preservation (normalized token sequence LCS/edit agreement).
pub fn compute_formula_cdm(reference: &str, hypothesis: &str) -> f64 {
    let ref_toks = tokenize_math_symbols(reference);
    let hyp_toks = tokenize_math_symbols(hypothesis);

    if ref_toks.is_empty() && hyp_toks.is_empty() {
        return 100.0;
    }
    if ref_toks.is_empty() || hyp_toks.is_empty() {
        return 0.0;
    }

    // 1. Order-preserving LCS match count (rewards exact spatial/structural symbol correspondence)
    let m = ref_toks.len();
    let n = hyp_toks.len();
    let mut lcs = vec![vec![0usize; n + 1]; m + 1];
    for i in 1..=m {
        for j in 1..=n {
            if ref_toks[i - 1] == hyp_toks[j - 1] {
                lcs[i][j] = lcs[i - 1][j - 1] + 1;
            } else {
                lcs[i][j] = lcs[i - 1][j].max(lcs[i][j - 1]);
            }
        }
    }
    let ordered_matches = lcs[m][n] as f64;
    let ordered_f1 = (2.0 * ordered_matches) / (m + n) as f64;

    // 2. Symbol multiset bipartite F1 (character detection recall/precision)
    let mut ref_counts: HashMap<&str, usize> = HashMap::new();
    for t in &ref_toks {
        *ref_counts.entry(t.as_str()).or_insert(0) += 1;
    }
    let mut bag_matches = 0usize;
    for t in &hyp_toks {
        if let Some(cnt) = ref_counts.get_mut(t.as_str()) {
            if *cnt > 0 {
                *cnt -= 1;
                bag_matches += 1;
            }
        }
    }
    let bag_f1 = (2.0 * bag_matches as f64) / (m + n) as f64;

    // Blend ordered structural CDM (80%) and symbol detection F1 (20%)
    ((0.80 * ordered_f1 + 0.20 * bag_f1).clamp(0.0, 1.0)) * 100.0
}

/// Reading Order Sequence Similarity in [0.0, 100.0] via normalized block-ID edit distance.
pub fn compute_reading_order_similarity(gt_ids: &[String], pred_ids: &[String]) -> f64 {
    let denom = gt_ids.len().max(pred_ids.len());
    if denom == 0 {
        return 100.0;
    }
    let dist = levenshtein(gt_ids, pred_ids) as f64;
    ((1.0 - dist / denom as f64).clamp(0.0, 1.0)) * 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::GroundTruthCell;
    use doc_ir::BBoxNorm;

    #[test]
    fn omnidoc_v16_formula_and_teds_exactness() {
        assert!((compute_text_edit_similarity("hello world", "hello world") - 100.0).abs() < 1e-6);
        assert!((compute_formula_cdm("E = m * c^2", "E = m \\cdot c^{2}") - 100.0).abs() < 1e-6);
        assert!(compute_formula_cdm("a^2 + b^2 = c^2", "a^2 + b^2 = d^2") < 92.0);

        let gt = GroundTruthTable {
            table_id: 0,
            page_index: 0,
            num_rows: 2,
            num_cols: 2,
            cells: vec![
                GroundTruthCell {
                    row: 0,
                    col: 0,
                    rowspan: 1,
                    colspan: 2,
                    text: "HEADER".into(),
                    bbox_norm: BBoxNorm::new(0.0, 0.0, 1.0, 0.5),
                },
                GroundTruthCell {
                    row: 1,
                    col: 0,
                    rowspan: 1,
                    colspan: 1,
                    text: "A".into(),
                    bbox_norm: BBoxNorm::new(0.0, 0.5, 0.5, 1.0),
                },
                GroundTruthCell {
                    row: 1,
                    col: 1,
                    rowspan: 1,
                    colspan: 1,
                    text: "B".into(),
                    bbox_norm: BBoxNorm::new(0.5, 0.5, 1.0, 1.0),
                },
            ],
        };
        let pred = vec![
            (0, 0, 1, 2, "HEADER".to_string()),
            (1, 0, 1, 1, "A".to_string()),
            (1, 1, 1, 1, "B".to_string()),
        ];
        let (teds, teds_s) = compute_table_teds_tree(&gt, &pred);
        assert!((teds - 100.0).abs() < 1e-6);
        assert!((teds_s - 100.0).abs() < 1e-6);

        let ro = compute_reading_order_similarity(
            &["b1".into(), "b2".into(), "b3".into()],
            &["b1".into(), "b2".into(), "b3".into()],
        );
        assert!((ro - 100.0).abs() < 1e-6);
    }
}
