import test from 'node:test';
import assert from 'node:assert/strict';
import { BENCHMARK_SUITE } from '../data/benchmarkReport';
import {
  classifyResidualSeverity,
  computeErrorReductionPct,
  filterSpansByStatus,
  formatCaseAuditJson,
  formatCaseMarkdown,
  summarizeSpanStatuses,
} from './forensicMetrics';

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
  assert.equal(computeErrorReductionPct(0.4499, 0.0135), 97.0);
  assert.equal(computeErrorReductionPct(0.1774, 0.0135), 92.4);
  assert.equal(computeErrorReductionPct(0.0, 0.0), 0);
});

test('classifyResidualSeverity flags high obliteration or residual as critical', () => {
  assert.equal(classifyResidualSeverity(0.282, 0.0), 'verified');
  assert.equal(classifyResidualSeverity(0.42, 0.0), 'marginal');
  assert.equal(classifyResidualSeverity(0.708, 0.0), 'critical');
  assert.equal(classifyResidualSeverity(0.2, 0.25), 'critical');
});

test('summarizeSpanStatuses counts all status buckets accurately', () => {
  const case04 = BENCHMARK_SUITE.cases.find((c) => c.caseNumber === '04')!;
  const summary = summarizeSpanStatuses(case04.spans);
  assert.deepEqual(summary, {
    total: 4,
    verified: 1,
    corrected: 3,
    needsReview: 0,
  });
});

test('formatCaseMarkdown emits explicit NEEDS_HUMAN_REVIEW marker and LaTeX blocks', () => {
  const case07 = BENCHMARK_SUITE.cases.find((c) => c.caseNumber === '07')!;
  const md07 = formatCaseMarkdown(case07);
  assert.match(md07, /NEEDS_HUMAN_REVIEW span="c07_p0_obliterated"/);
  assert.match(md07, /REF CODE: 5519-8820/);

  const case06 = BENCHMARK_SUITE.cases.find((c) => c.caseNumber === '06')!;
  const md06 = formatCaseMarkdown(case06);
  assert.match(md06, /\| METRIC \| QUARTERLY AUDIT SUMMARY \(COLSPAN=2\) \|/);
  assert.match(md06, /\$\$E = mc\^2/);
});

test('formatCaseAuditJson emits valid doc-ir JSON with normalized coordinates', () => {
  const case01 = BENCHMARK_SUITE.cases.find((c) => c.caseNumber === '01')!;
  const raw = formatCaseAuditJson(case01);
  const parsed = JSON.parse(raw);
  assert.equal(parsed.schema, 'forensic-pdf/doc-ir/v1');
  assert.equal(parsed.species, 'MrcLayered');
  assert.equal(parsed.spans.length, 5);
  assert.equal(parsed.metrics.full_engine_cer, 0);
});
