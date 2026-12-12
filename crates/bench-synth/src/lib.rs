//! Pure-Rust Synthetic Degraded PDF Testbed & local proxy metrics.
pub mod evaluator;
pub mod generator;
pub mod omnidoc;
pub mod types;

pub use evaluator::{
    compute_cer, compute_hallucination_recall, compute_teds, compute_wer, BenchmarkMetrics,
};
pub use generator::generate_full_testbed;
pub use tempfile::{tempdir, TempDir};
pub use omnidoc::{
    compute_formula_cdm, compute_reading_order_similarity, compute_table_teds_tree,
    compute_text_edit_similarity, tokenize_math_symbols, OmniDocBenchScore,
};
pub use types::{
    GroundTruthCell, GroundTruthDocument, GroundTruthRegion, GroundTruthTable, SynthCaseSpec,
};
