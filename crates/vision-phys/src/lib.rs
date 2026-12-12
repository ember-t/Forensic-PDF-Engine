//! Geometric Dewarping, Beer-Lambert SVD Multi-Physical Views, Recursive XY-Cut Multi-Column Layout,
//! and Unified Ruled + Booktabs/Borderless Table Skeleton Layer.
pub mod dewarp;
pub mod layout;
pub mod table;
pub mod views;

pub use dewarp::{dewarp_page, DewarpEstimate};
pub use layout::{detect_reading_order_lines, DetectedLayoutLine};
pub use table::{extract_table_skeleton, PhysicalTableCell, PhysicalTableGrid};
pub use views::{
    compute_foreground_iou, compute_psnr, detect_text_line_regions, make_high_res_crop,
    otsu_threshold_rgb, synthesize_physical_views, PhysicalViewSet,
};

#[cfg(test)]
mod tests {
    use super::*;
    use bench_synth::{compute_reading_order_similarity, generate_full_testbed};
    use pdf_forensics::PdfForensicUnpacker;
    use std::collections::HashSet;

    #[test]
    fn algorithmic_vision_suite_cases_04_06_08_09_10() {
        let tmp = std::env::temp_dir().join("forensic_pdf_vision_v16_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let docs = generate_full_testbed(&tmp).expect("generate 10-case testbed");

        // 1. Case 04: Red seal + blue ink + skew/curl
        let c4 = docs.iter().find(|d| d.case_id.starts_with("case_04")).unwrap();
        let u4 = PdfForensicUnpacker::from_file(std::path::Path::new(&c4.pdf_path)).unwrap();
        let a4 = u4.unpack_page(0).unwrap();
        let v4 = synthesize_physical_views(&a4.raw_raster_images[0]);
        let clean4 = image::open(&c4.clean_reference_images[0]).unwrap().to_rgb8();
        let psnr4_raw = compute_psnr(&clean4, &a4.raw_raster_images[0]);
        let psnr4_enh = compute_psnr(&clean4, &v4.view_destamp);
        println!(
            "Case 04: skew={:+.2}deg curl={:+.1}px asym={:+.1}px stain={:.3} PSNR {:.2}->{:.2} dB",
            v4.dewarp.skew_deg,
            v4.dewarp.curve_amp_px,
            v4.dewarp.curve_asym_px,
            v4.chromatic_stain_energy,
            psnr4_raw,
            psnr4_enh
        );
        assert!(psnr4_enh > psnr4_raw + 2.0, "Case 04 PSNR should jump significantly");

        // 2. Case 06: Ruled table with colspan=2
        let c6 = docs.iter().find(|d| d.case_id.starts_with("case_06")).unwrap();
        let u6 = PdfForensicUnpacker::from_file(std::path::Path::new(&c6.pdf_path)).unwrap();
        let a6 = u6.unpack_page(0).unwrap();
        let v6 = synthesize_physical_views(&a6.raw_raster_images[0]);
        let t6 = extract_table_skeleton(&v6.view_destamp);
        println!(
            "Case 06 Ruled Table: {} grids, grid0={:?}",
            t6.len(),
            t6.first().map(|g| (g.num_rows, g.num_cols, g.cells.len(), g.inferred_borderless_cols))
        );
        assert_eq!(t6.len(), 1);
        assert_eq!(t6[0].num_rows, 4);
        assert_eq!(t6[0].num_cols, 3);
        assert_eq!(t6[0].cells.len(), 11);

        // 3. Case 08: Two-column academic paper with banner + formulas (Recursive XY-Cut)
        let c8 = docs.iter().find(|d| d.case_id.starts_with("case_08")).unwrap();
        let u8 = PdfForensicUnpacker::from_file(std::path::Path::new(&c8.pdf_path)).unwrap();
        let a8 = u8.unpack_page(0).unwrap();
        let v8 = synthesize_physical_views(&a8.raw_raster_images[0]);
        let lines8 = detect_reading_order_lines(&v8.view_destamp, &[]);
        let gt_ids: Vec<String> = c8.regions.iter().map(|r| r.id.clone()).collect();
        let mut pred_ids = Vec::new();
        let mut seen = HashSet::new();
        for l in &lines8 {
            let mut best = None;
            let mut best_ov = 0.0f32;
            for r in &c8.regions {
                let ix = (l.bbox_norm.x1.min(r.bbox_norm.x1) - l.bbox_norm.x0.max(r.bbox_norm.x0)).max(0.0);
                let iy = (l.bbox_norm.y1.min(r.bbox_norm.y1) - l.bbox_norm.y0.max(r.bbox_norm.y0)).max(0.0);
                let la = ((l.bbox_norm.x1 - l.bbox_norm.x0) * (l.bbox_norm.y1 - l.bbox_norm.y0)).max(1e-6);
                let ra = ((r.bbox_norm.x1 - r.bbox_norm.x0) * (r.bbox_norm.y1 - r.bbox_norm.y0)).max(1e-6);
                let ov = (ix * iy) / la.min(ra);
                if ov > best_ov && ov >= 0.20 {
                    best_ov = ov;
                    best = Some(r.id.clone());
                }
            }
            if let Some(id) = best {
                if seen.insert(id.clone()) {
                    pred_ids.push(id);
                }
            }
        }
        let ro8 = compute_reading_order_similarity(&gt_ids, &pred_ids);
        println!(
            "Case 08 XY-Cut: detected {} lines, RO={:.2}%\n  GT:   {:?}\n  Pred: {:?}",
            lines8.len(),
            ro8,
            gt_ids,
            pred_ids
        );
        assert!(ro8 >= 95.0, "Two-column XY-Cut reading order should be >= 95%, got {:.2}%", ro8);

        // 4. Case 09: Academic Three-Line Booktabs table (ZERO vertical lines, colspan=2)
        let c9 = docs.iter().find(|d| d.case_id.starts_with("case_09")).unwrap();
        let u9 = PdfForensicUnpacker::from_file(std::path::Path::new(&c9.pdf_path)).unwrap();
        let a9 = u9.unpack_page(0).unwrap();
        let v9 = synthesize_physical_views(&a9.raw_raster_images[0]);
        let t9 = extract_table_skeleton(&v9.view_destamp);
        println!(
            "Case 09 Booktabs Table: {} grids, grid0={:?}",
            t9.len(),
            t9.first().map(|g| (g.num_rows, g.num_cols, g.cells.len(), g.inferred_borderless_cols))
        );
        if let Some(g) = t9.first() {
            for cell in &g.cells {
                println!("  cell r={} c={} rs={} cs={} bbox={:?}", cell.row, cell.col, cell.rowspan, cell.colspan, cell.bbox_norm);
            }
        }
        assert_eq!(t9.len(), 1, "Booktabs 3-line table must be detected");
        assert!(t9[0].inferred_borderless_cols);
        assert_eq!(t9[0].num_rows, 4);
        assert_eq!(t9[0].num_cols, 3);
        assert_eq!(t9[0].cells.len(), 11);

        // 5. Case 10: Unseen Violet+Teal dual watermarks + heavy 6.2deg rotation + 10px curl
        let c10 = docs.iter().find(|d| d.case_id.starts_with("case_10")).unwrap();
        let u10 = PdfForensicUnpacker::from_file(std::path::Path::new(&c10.pdf_path)).unwrap();
        let a10 = u10.unpack_page(0).unwrap();
        let v10 = synthesize_physical_views(&a10.raw_raster_images[0]);
        let clean10 = image::open(&c10.clean_reference_images[0]).unwrap().to_rgb8();
        let psnr10_raw = compute_psnr(&clean10, &a10.raw_raster_images[0]);
        let psnr10_enh = compute_psnr(&clean10, &v10.view_destamp);
        println!(
            "Case 10 Violet+Teal+6.2deg: skew={:+.2}deg curl={:+.1}px asym={:+.1}px stain={:.3} PSNR {:.2}->{:.2} dB",
            v10.dewarp.skew_deg,
            v10.dewarp.curve_amp_px,
            v10.dewarp.curve_asym_px,
            v10.chromatic_stain_energy,
            psnr10_raw,
            psnr10_enh
        );
        assert!(psnr10_enh > psnr10_raw + 3.0, "Case 10 Beer-Lambert+Dewarp PSNR must improve strongly");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

