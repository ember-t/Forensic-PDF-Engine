use doc_ir::{BBoxNorm, PdfSpecies};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundTruthRegion {
    pub id: String,
    pub page_index: usize,
    pub bbox_norm: BBoxNorm,
    pub text: String,
    pub is_math: bool,
    pub is_critical_numeric: bool,
    pub is_unreadable: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundTruthCell {
    pub row: usize,
    pub col: usize,
    pub rowspan: usize,
    pub colspan: usize,
    pub text: String,
    pub bbox_norm: BBoxNorm,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundTruthTable {
    pub table_id: usize,
    pub page_index: usize,
    pub num_rows: usize,
    pub num_cols: usize,
    pub cells: Vec<GroundTruthCell>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundTruthDocument {
    pub case_id: String,
    pub description: String,
    pub expected_species: PdfSpecies,
    pub pdf_path: String,
    pub clean_reference_images: Vec<String>,
    pub page_count: usize,
    pub regions: Vec<GroundTruthRegion>,
    pub tables: Vec<GroundTruthTable>,
}

#[derive(Debug, Clone, Copy)]
pub struct SynthCaseSpec {
    pub case_id: &'static str,
    pub expected_species: PdfSpecies,
}
