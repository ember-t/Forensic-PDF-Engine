import test from 'node:test';
import assert from 'node:assert/strict';
import { BENCHMARK_SUITE } from '../data/benchmarkReport';
import {
  classifyResidualSeverity,
  computeErrorReductionPct,
  computeOmniDocOverall,
  filterSpansByStatus,
  formatCaseAuditJson,
  formatCaseMarkdown,
  summarizeSpanStatuses,
} from './forensicMetrics';

test('BENCHMARK_SUITE contains all 10 verified OmniDocBench v1.6 cases exceeding 96% target', () => {
  assert.equal(BENCHMARK_SUITE.cases.length, 10);
  assert.equal(BENCHMARK_SUITE.speciesTotalCount, 10);
  assert.equal(BENCHMARK_SUITE.speciesCorrectCount, 10);
  assert.ok(BENCHMARK_SUITE.omnidocV16.overallScore >= 96.0);
  assert.equal(
    computeOmniDocOverall(
      BENCHMARK_SUITE.omnidocV16.textEditSimilarity,
      BENCHMARK_SUITE.omnidocV16.tableTeds,
      BENCHMARK_SUITE.omnidocV16.formulaCdm
    ),
    BENCHMARK_SUITE.omnidocV16.overallScore
  );
});

test('filterSpansByStatus preserves order and isolates NeedsHumanReview spans', () => {
  const case07 = BENCHMARK_SUITE.cases.find((c) => c.caseNumber === '07');
  assert.ok(case07, 'Case 07 must exist in benchmark suite');

  const all = filterSpansByStatus(case07.spans, 'All');
  assert.equal(all.length, 3);

  const needsReview = filterSpansByStatus(case07.spans, 'NeedsHumanReview');
  assert.equal(needsReview.length, 1);
  assert.equal(needsReview[0].id, 'c07_p0_obliterated');

  const corrected = filterSpansByStatus(case07.spans, 'Corrected');
  assert.equal(corrected.length, 1);
  assert.equal(corrected[0].id, 'c07_p0_refcode');
});

test('computeErrorReductionPct calculates exact reduction and guards zero baseline', () => {
  assert.equal(computeErrorReductionPct(0.3982, 0.0095), 97.6);
  assert.equal(computeErrorReductionPct(0.1662, 0.0095), 94.3);
  assert.equal(computeErrorReductionPct(0.0, 0.0), 0);
});

test('computeOmniDocOverall computes official 3-pillar composite score', () => {
  assert.equal(computeOmniDocOverall(99.85, 100.0, 95.45), 98.43);
  assert.equal(computeOmniDocOverall(100.0, 100.0, 100.0), 100.0);
});

test('classifyResidualSeverity flags high obliteration or residual as critical', () => {
  assert.equal(classifyResidualSeverity(0.282, 0.0), 'verified');
  assert.equal(classifyResidualSeverity(0.42, 0.0), 'marginal');
  assert.equal(classifyResidualSeverity(0.708, 0.0), 'critical');
  assert.equal(classifyResidualSeverity(0.2, 0.25), 'critical');
});

test('summarizeSpanStatuses counts all status buckets accurately', () => {
  const case08 = BENCHMARK_SUITE.cases.find((c) => c.caseNumber === '08')!;
  const summary = summarizeSpanStatuses(case08.spans);
  assert.equal(summary.total, 13);
  assert.equal(summary.verified, 12);
  assert.equal(summary.corrected, 1);
  assert.equal(summary.needsReview, 0);
});

test('formatCaseMarkdown emits explicit NEEDS_HUMAN_REVIEW marker, Booktabs table, and LaTeX blocks', () => {
  const case07 = BENCHMARK_SUITE.cases.find((c) => c.caseNumber === '07')!;
  const md07 = formatCaseMarkdown(case07);
  assert.match(md07, /NEEDS_HUMAN_REVIEW span="c07_p0_obliterated"/);
  assert.match(md07, /REF CODE: 5519-8820/);

  const case09 = BENCHMARK_SUITE.cases.find((c) => c.caseNumber === '09')!;
  const md09 = formatCaseMarkdown(case09);
  assert.match(md09, /\| MODEL \| OMNIDOC METRICS \|/);
  assert.match(md09, /\| FORENSIC \| 98\.65 \| 99\.40 \|/);

  const case08 = BENCHMARK_SUITE.cases.find((c) => c.caseNumber === '08')!;
  const md08 = formatCaseMarkdown(case08);
  assert.match(md08, /\$\$E = m \* c\^2\$\$/);
});

test('formatCaseAuditJson emits valid doc-ir JSON with OmniDocBench v1.6 metrics', () => {
  const case10 = BENCHMARK_SUITE.cases.find((c) => c.caseNumber === '10')!;
  const raw = formatCaseAuditJson(case10);
  const parsed = JSON.parse(raw);
  assert.equal(parsed.schema, 'forensic-pdf/doc-ir/v2');
  assert.equal(parsed.species, 'SevereRasterScan');
  assert.equal(parsed.spans.length, 4);
  assert.equal(parsed.metrics.full_engine_cer, 0);
  assert.equal(parsed.metrics.text_edit_similarity, 100);
  assert.equal(parsed.metrics.reading_order_similarity, 100);
});
