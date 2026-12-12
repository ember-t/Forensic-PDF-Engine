import type {
  AuditFilterStatus,
  BenchmarkCaseRecord,
  ForensicSpanRecord,
} from '../types/forensic';

export type ResidualSeverity = 'verified' | 'marginal' | 'critical';

/**
 * Filters forensic spans by audit status while preserving reading order.
 */
export function filterSpansByStatus(
  spans: readonly ForensicSpanRecord[],
  filter: AuditFilterStatus
): ForensicSpanRecord[] {
  if (filter === 'All') {
    return [...spans];
  }
  return spans.filter((span) => span.auditStatus === filter);
}

/**
 * Computes relative error reduction percentage from baseline CER to full-engine CER.
 * Returns 0 when baseline CER is 0 to avoid NaN/Infinity.
 */
export function computeErrorReductionPct(
  baselineCer: number,
  fullEngineCer: number
): number {
  if (baselineCer <= 0) {
    return 0;
  }
  const pct = ((baselineCer - fullEngineCer) / baselineCer) * 100;
  return Math.round(pct * 10) / 10;
}

/**
 * Classifies inverse-render residual & obliteration scores into clinical severity bands.
 */
export function classifyResidualSeverity(
  renderResidualScore: number,
  obliterationRatio: number
): ResidualSeverity {
  if (obliterationRatio >= 0.18 || renderResidualScore >= 0.65) {
    return 'critical';
  }
  if (renderResidualScore >= 0.35) {
    return 'marginal';
  }
  return 'verified';
}

/**
 * Counts spans per audit status for deterministic status summaries.
 */
export function summarizeSpanStatuses(spans: readonly ForensicSpanRecord[]): {
  total: number;
  verified: number;
  corrected: number;
  needsReview: number;
} {
  let verified = 0;
  let corrected = 0;
  let needsReview = 0;
  for (const span of spans) {
    if (span.auditStatus === 'Verified') verified += 1;
    else if (span.auditStatus === 'Corrected') corrected += 1;
    else needsReview += 1;
  }
  return {
    total: spans.length,
    verified,
    corrected,
    needsReview,
  };
}

/**
 * Formats a forensic case into clean, auditable Markdown mirroring crates/doc-ir export.
 */
export function formatCaseMarkdown(record: BenchmarkCaseRecord): string {
  const lines: string[] = [
    `# ${record.title}`,
    '',
    `> Species: \`${record.species}\` | Pages: \`${record.pageCount}\` | Full CER: \`${record.fullEngineCer.toFixed(4)}\` | WER: \`${record.fullEngineWer.toFixed(4)}\``,
    '',
  ];

  const tableCells = record.spans.filter((s) => s.kind === 'TableCell' && s.tableCell);
  const nonTableSpans = record.spans.filter((s) => s.kind !== 'TableCell');

  if (tableCells.length > 0) {
    lines.push('## Reconstructed Table (R*-Tree Topology)');
    lines.push('');
    const rows = new Map<number, ForensicSpanRecord[]>();
    for (const cell of tableCells) {
      const r = cell.tableCell!.row;
      const bucket = rows.get(r) ?? [];
      bucket.push(cell);
      rows.set(r, bucket);
    }
    const sortedRows = [...rows.entries()].sort((a, b) => a[0] - b[0]);
    for (const [idx, [, cells]] of sortedRows.entries()) {
      const sortedCells = [...cells].sort(
        (a, b) => (a.tableCell?.col ?? 0) - (b.tableCell?.col ?? 0)
      );
      lines.push(`| ${sortedCells.map((c) => c.content).join(' | ')} |`);
      if (idx === 0) {
        lines.push(`| ${sortedCells.map(() => '---').join(' | ')} |`);
      }
    }
    lines.push('');
  }

  for (const span of nonTableSpans) {
    if (span.auditStatus === 'NeedsHumanReview') {
      const b = span.bboxNorm;
      lines.push(
        `<!-- NEEDS_HUMAN_REVIEW span="${span.id}" page=${span.pageIndex} bbox=[${b.x.toFixed(3)}, ${b.y.toFixed(3)}, ${b.w.toFixed(3)}, ${b.h.toFixed(3)}] obliteration=${span.obliterationRatio.toFixed(3)} residual=${span.renderResidualScore.toFixed(3)} -->`
      );
      lines.push(`**[NEEDS HUMAN REVIEW: ${span.id}]**`);
      lines.push('');
    } else if (span.kind === 'LatexMath') {
      lines.push(`$$${span.content}$$`);
      lines.push('');
    } else {
      const stitchPrefix = span.stitchedFromPrevPage
        ? '<!-- stitched-from-previous-page --> '
        : '';
      lines.push(`${stitchPrefix}${span.content}`);
      lines.push('');
    }
  }

  return lines.join('\n').trim() + '\n';
}

/**
 * Serializes a case into lossless doc-ir compatible audit JSON.
 */
export function formatCaseAuditJson(record: BenchmarkCaseRecord): string {
  const payload = {
    schema: 'forensic-pdf/doc-ir/v1',
    case_id: record.id,
    species: record.species,
    species_correct: record.speciesCorrect,
    page_count: record.pageCount,
    metrics: {
      baseline_a_cer: record.baselineACer,
      baseline_b_cer: record.baselineBCer,
      tribunal_cer: record.tribunalCer,
      full_engine_cer: record.fullEngineCer,
      full_engine_wer: record.fullEngineWer,
      teds_score: record.tedsScore,
      hallucination_recall: record.hallucinationRecall,
      runtime_seconds: record.runtimeSeconds,
    },
    spans: record.spans.map((span) => ({
      id: span.id,
      page_index: span.pageIndex,
      bbox_norm: span.bboxNorm,
      kind: span.kind,
      content: span.content,
      extraction_path: span.extractionPath,
      consensus_entropy: span.consensusEntropy,
      visual_grounding_delta: span.visualGroundingDelta,
      render_residual_score: span.renderResidualScore,
      obliteration_ratio: span.obliterationRatio,
      retry_rounds: span.retryRounds,
      audit_status: span.auditStatus,
    })),
  };

  return JSON.stringify(payload, null, 2);
}
