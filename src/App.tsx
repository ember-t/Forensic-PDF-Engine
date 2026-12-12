import { useMemo, useState } from 'react';
import { AlertTriangle, CheckCircle2, RefreshCw } from 'lucide-react';
import { BENCHMARK_SUITE } from './data/benchmarkReport';
import type {
  AuditFilterStatus,
  ExportPreviewTab,
  PhysicalLayerMode,
  WorkbenchView,
} from './types/forensic';
import {
  filterSpansByStatus,
  formatCaseAuditJson,
  formatCaseMarkdown,
  summarizeSpanStatuses,
} from './utils/forensicMetrics';
import { TopBar } from './components/TopBar';
import { PageForensicCanvas } from './components/PageForensicCanvas';
import { SpanDetailPanel } from './components/SpanDetailPanel';
import { AblationMatrixView } from './components/AblationMatrixView';
import { ArchitectureView } from './components/ArchitectureView';

const STATUS_FILTERS: { id: AuditFilterStatus; label: string }[] = [
  { id: 'All', label: 'All' },
  { id: 'Verified', label: 'Verified' },
  { id: 'Corrected', label: 'Corrected' },
  { id: 'NeedsHumanReview', label: 'Needs Review' },
];

export default function App() {
  const [activeView, setActiveView] = useState<WorkbenchView>('workbench');
  const [activeCaseId, setActiveCaseId] = useState<string>(
    'case_04_stamp_warp_bleed_scan'
  );
  const [layerMode, setLayerMode] = useState<PhysicalLayerMode>('Raw');
  const [statusFilter, setStatusFilter] = useState<AuditFilterStatus>('All');
  const [selectedSpanId, setSelectedSpanId] = useState<string | null>('c04_p0_l1');
  const [inspectorTab, setInspectorTab] = useState<ExportPreviewTab>('inspector');
  const [exportConfirmed, setExportConfirmed] = useState(false);

  const activeCase = useMemo(
    () =>
      BENCHMARK_SUITE.cases.find((c) => c.id === activeCaseId) ??
      BENCHMARK_SUITE.cases[0],
    [activeCaseId]
  );

  const statusCounts = useMemo(
    () => summarizeSpanStatuses(activeCase.spans),
    [activeCase]
  );

  const filteredSpans = useMemo(
    () => filterSpansByStatus(activeCase.spans, statusFilter),
    [activeCase, statusFilter]
  );

  const selectedSpan = useMemo(() => {
    if (filteredSpans.length === 0) return null;
    return (
      filteredSpans.find((s) => s.id === selectedSpanId) ?? filteredSpans[0]
    );
  }, [filteredSpans, selectedSpanId]);

  const caseMarkdown = useMemo(() => formatCaseMarkdown(activeCase), [activeCase]);
  const caseAuditJson = useMemo(() => formatCaseAuditJson(activeCase), [activeCase]);

  const handleSelectCase = (caseId: string) => {
    const nextCase = BENCHMARK_SUITE.cases.find((c) => c.id === caseId);
    setActiveCaseId(caseId);
    setStatusFilter('All');
    setLayerMode('Raw');
    if (nextCase && nextCase.spans.length > 0) {
      const reviewSpan = nextCase.spans.find(
        (s) => s.auditStatus === 'NeedsHumanReview'
      );
      setSelectedSpanId((reviewSpan ?? nextCase.spans[0]).id);
    } else {
      setSelectedSpanId(null);
    }
  };

  const handleInspectCaseFromMatrix = (caseId: string) => {
    handleSelectCase(caseId);
    setActiveView('workbench');
  };

  const handleExportAuditJson = async () => {
    setActiveView('workbench');
    setInspectorTab('json');
    try {
      await navigator.clipboard.writeText(caseAuditJson);
    } catch {
      // Clipboard may be restricted in headless browser contexts; JSON tab still displays full payload.
    }
    setExportConfirmed(true);
    window.setTimeout(() => setExportConfirmed(false), 2000);
  };

  const handleSelectView = (view: WorkbenchView) => {
    setActiveView(view);
    window.scrollTo({ top: 0 });
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <TopBar
        activeView={activeView}
        onSelectView={handleSelectView}
        onExportJson={handleExportAuditJson}
        exportConfirmed={exportConfirmed}
      />

      <main className="mx-auto max-w-[1440px] px-5 py-5">
        <p className="mb-4 border-l-2 border-amber-600 bg-amber-50 px-4 py-2 text-sm text-amber-950">
          Synthetic demo · These sample spans and scores use annotated regions.
          Open the CLI-generated <code>review.html</code> to inspect a real OCR job.
        </p>
        {activeView === 'workbench' && (
          <div className="space-y-5">
            {/* Compact top KPI calibration bar */}
            <section
              aria-label="Engine benchmark summary"
              className="grid grid-cols-2 gap-px border border-slate-200 bg-slate-200 lg:grid-cols-4"
            >
              <div className="bg-white px-4 py-3">
                <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
                  Synthetic Overall
                </div>
                <div className="mt-0.5 flex items-baseline gap-2">
                  <span className="font-mono text-xl font-semibold text-blue-700 tabular-nums">
                    {BENCHMARK_SUITE.omnidocV16.overallScore.toFixed(2)}%
                  </span>
                  <span className="font-mono text-xs text-emerald-700 tabular-nums">
                    RO {BENCHMARK_SUITE.omnidocV16.readingOrderSimilarity.toFixed(0)}% · Token F1 {BENCHMARK_SUITE.omnidocV16.formulaCdm.toFixed(2)}%
                  </span>
                </div>
              </div>
              <div className="bg-white px-4 py-3">
                <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
                  Mean Full CER (10 Cases)
                </div>
                <div className="mt-0.5 flex items-baseline gap-2">
                  <span className="font-mono text-xl font-semibold text-slate-900 tabular-nums">
                    {BENCHMARK_SUITE.meanFullEngineCer.toFixed(4)}
                  </span>
                  <span className="font-mono text-xs text-slate-500 tabular-nums">
                    vs {BENCHMARK_SUITE.meanBaselineACer.toFixed(4)} Base A
                  </span>
                </div>
              </div>
              <div className="bg-white px-4 py-3">
                <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
                  Table TEDS / TEDS-S
                </div>
                <div className="mt-0.5 flex items-baseline gap-2">
                  <span className="font-mono text-xl font-semibold text-emerald-700 tabular-nums">
                    {BENCHMARK_SUITE.omnidocV16.tableTeds.toFixed(2)}%
                  </span>
                  <span className="text-xs text-slate-500">
                    Ruled (06) + Booktabs (09)
                  </span>
                </div>
              </div>
              <div className="bg-white px-4 py-3">
                <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
                  Hallucination Recall
                </div>
                <div className="mt-0.5 flex items-baseline gap-2">
                  <span className="font-mono text-xl font-semibold text-emerald-700 tabular-nums">
                    {BENCHMARK_SUITE.hallucinationRecall.toFixed(4)}
                  </span>
                  <span className="text-xs text-slate-500">
                    Species {BENCHMARK_SUITE.speciesCorrectCount}/{BENCHMARK_SUITE.speciesTotalCount} · 1 occlusion probe
                  </span>
                </div>
              </div>
            </section>

            {/* Asymmetric 3-column forensic workbench */}
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 lg:items-start">
              {/* Left Rail: 10 Adversarial PDF Cases */}
              <aside
                aria-label="Adversarial PDF cases"
                className="border border-slate-200 bg-white lg:col-span-3"
              >
                <div className="border-b border-slate-200 bg-slate-50 px-3.5 py-2.5">
                  <h1 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                    Synthetic Testbed (10 Cases)
                  </h1>
                </div>
                <div className="divide-y divide-slate-200">
                  {BENCHMARK_SUITE.cases.map((item) => {
                    const isSelected = item.id === activeCase.id;
                    const hasReview = item.spans.some(
                      (s) => s.auditStatus === 'NeedsHumanReview'
                    );
                    return (
                      <button
                        key={item.id}
                        type="button"
                        aria-pressed={isSelected}
                        onClick={() => handleSelectCase(item.id)}
                        className={`block w-full px-3.5 py-3 text-left transition-colors focus-visible:outline-2 focus-visible:outline-inset focus-visible:outline-blue-700 ${
                          isSelected
                            ? 'bg-blue-50/80 text-slate-900'
                            : 'bg-white text-slate-700 hover:bg-slate-50'
                        }`}
                      >
                        <div className="flex items-baseline justify-between gap-2">
                          <span
                            className={`text-xs font-semibold ${
                              isSelected ? 'text-blue-700' : 'text-slate-900'
                            }`}
                          >
                            {item.caseNumber} · {item.shortTitle}
                          </span>
                          <span className="font-mono text-[11px] font-semibold text-slate-700 tabular-nums">
                            CER {item.fullEngineCer.toFixed(4)}
                          </span>
                        </div>
                        <div className="mt-1 flex items-center justify-between text-[11px] text-slate-500">
                          <span className="font-mono">{item.species}</span>
                          <span className="font-mono tabular-nums">
                            {hasReview ? '1 NeedsReview' : `${item.runtimeSeconds.toFixed(1)}s`}
                          </span>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </aside>

              {/* Center Stage: Calibrated Forensic Page Canvas + Case Diagnostics + Span Ledger */}
              <div className="space-y-4 lg:col-span-5">
                <div className="border border-slate-200 bg-white px-4 py-3">
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <h2 className="text-sm font-semibold text-slate-900">
                      Case {activeCase.caseNumber}: {activeCase.title}
                    </h2>
                    <span className="font-mono text-xs text-slate-500 tabular-nums">
                      {activeCase.pageCount}p · {activeCase.runtimeSeconds.toFixed(1)}s
                    </span>
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-slate-600">
                    {activeCase.pipelinePathSummary}
                  </p>
                  <div className="mt-3 grid grid-cols-2 gap-px border border-slate-200 bg-slate-200 sm:grid-cols-4">
                    {activeCase.diagnostics.map((diag) => (
                      <div key={diag.label} className="bg-slate-50/70 px-2.5 py-2">
                        <div className="text-[10px] font-medium uppercase tracking-wider text-slate-500">
                          {diag.label}
                        </div>
                        <div className="mt-0.5 font-mono text-xs font-semibold text-slate-900 tabular-nums">
                          {diag.value}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <PageForensicCanvas
                  activeCase={activeCase}
                  visibleSpans={filteredSpans}
                  selectedSpanId={selectedSpan?.id ?? null}
                  onSelectSpan={(id) => {
                    setSelectedSpanId(id);
                    setInspectorTab('inspector');
                  }}
                  layerMode={layerMode}
                  onChangeLayerMode={setLayerMode}
                />

                {/* Span Audit Ledger with Status Filter */}
                <section className="border border-slate-200 bg-white">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50 px-4 py-2.5">
                    <div className="text-xs font-semibold text-slate-800">
                      Document Spans ({filteredSpans.length} / {statusCounts.total})
                    </div>
                    <div
                      className="flex items-center gap-1"
                      role="group"
                      aria-label="Filter spans by audit status"
                    >
                      {STATUS_FILTERS.map((f) => {
                        const active = statusFilter === f.id;
                        return (
                          <button
                            key={f.id}
                            type="button"
                            aria-pressed={active}
                            onClick={() => {
                              setStatusFilter(f.id);
                              const next = filterSpansByStatus(activeCase.spans, f.id);
                              setSelectedSpanId(next[0]?.id ?? null);
                            }}
                            className={`rounded px-2 py-1 text-[11px] font-medium transition-colors focus-visible:outline-2 focus-visible:outline-blue-700 ${
                              active
                                ? 'bg-slate-900 text-white'
                                : 'text-slate-600 hover:bg-slate-200/70'
                            }`}
                          >
                            {f.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {filteredSpans.length === 0 ? (
                    <div className="px-4 py-6 text-center">
                      <p className="text-xs text-slate-600">
                        No spans match the <span className="font-semibold">{statusFilter}</span> filter in Case {activeCase.caseNumber}.
                      </p>
                      <button
                        type="button"
                        onClick={() => {
                          setStatusFilter('All');
                          setSelectedSpanId(activeCase.spans[0]?.id ?? null);
                        }}
                        className="mt-2.5 rounded border border-slate-300 bg-white px-3 py-1 text-xs font-medium text-blue-700 hover:bg-slate-50"
                      >
                        Show all {statusCounts.total} spans
                      </button>
                    </div>
                  ) : (
                    <div className="divide-y divide-slate-200">
                      {filteredSpans.map((span) => {
                        const isSelected = selectedSpan?.id === span.id;
                        const StatusIcon =
                          span.auditStatus === 'NeedsHumanReview'
                            ? AlertTriangle
                            : span.auditStatus === 'Corrected'
                              ? RefreshCw
                              : CheckCircle2;
                        const iconClass =
                          span.auditStatus === 'NeedsHumanReview'
                            ? 'text-rose-700'
                            : span.auditStatus === 'Corrected'
                              ? 'text-amber-700'
                              : 'text-emerald-700';
                        return (
                          <button
                            key={span.id}
                            type="button"
                            aria-pressed={isSelected}
                            onClick={() => {
                              setSelectedSpanId(span.id);
                              setInspectorTab('inspector');
                            }}
                            className={`flex w-full items-center justify-between gap-3 px-4 py-2.5 text-left transition-colors ${
                              isSelected ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                            }`}
                          >
                            <div className="min-w-0 flex-1">
                              <div className="flex items-center gap-1.5">
                                <StatusIcon
                                  className={`h-3.5 w-3.5 shrink-0 ${iconClass}`}
                                  aria-hidden="true"
                                />
                                <span className="truncate font-mono text-xs font-medium text-slate-900">
                                  {span.content}
                                </span>
                              </div>
                              <div className="mt-0.5 font-mono text-[11px] text-slate-500 tabular-nums">
                                {span.id} · {span.auditStatus} · r={span.renderResidualScore.toFixed(3)} · ΔV={span.visualGroundingDelta.toFixed(2)}
                              </div>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </section>
              </div>

              {/* Right Column: Span Provenance Inspector / Lossless Markdown & AST JSON Tabs */}
              <aside
                aria-label="Forensic span provenance and AST export"
                className="border border-slate-200 bg-white lg:col-span-4"
              >
                <div
                  className="flex border-b border-slate-200 bg-slate-50"
                  role="tablist"
                  aria-label="Inspector output modes"
                >
                  {(
                    [
                      { id: 'inspector', label: 'Span Inspector' },
                      { id: 'markdown', label: 'Clean Markdown' },
                      { id: 'json', label: 'Audit AST JSON' },
                    ] as { id: ExportPreviewTab; label: string }[]
                  ).map((tab) => {
                    const active = inspectorTab === tab.id;
                    return (
                      <button
                        key={tab.id}
                        type="button"
                        role="tab"
                        aria-selected={active}
                        onClick={() => setInspectorTab(tab.id)}
                        className={`flex-1 border-b-2 px-3 py-2.5 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-inset focus-visible:outline-blue-700 ${
                          active
                            ? 'border-blue-700 bg-white text-blue-700'
                            : 'border-transparent text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {tab.label}
                      </button>
                    );
                  })}
                </div>

                {inspectorTab === 'inspector' && (
                  <SpanDetailPanel span={selectedSpan} />
                )}

                {inspectorTab === 'markdown' && (
                  <div className="p-4">
                    <div className="mb-2 text-[11px] font-medium uppercase tracking-wider text-slate-500">
                      crates/doc-ir · Lossless Markdown Export
                    </div>
                    <pre className="max-h-[560px] overflow-auto border border-slate-200 bg-slate-50 p-3 font-mono text-[11px] leading-relaxed text-slate-800 whitespace-pre-wrap">
                      <code>{caseMarkdown}</code>
                    </pre>
                  </div>
                )}

                {inspectorTab === 'json' && (
                  <div className="p-4">
                    <div className="mb-2 text-[11px] font-medium uppercase tracking-wider text-slate-500">
                      crates/doc-ir · Auditable AST JSON
                    </div>
                    <pre className="max-h-[560px] overflow-auto border border-slate-200 bg-slate-950 p-3 font-mono text-[11px] leading-relaxed text-slate-100">
                      <code>{caseAuditJson}</code>
                    </pre>
                  </div>
                )}
              </aside>
            </div>
          </div>
        )}

        {activeView === 'ablation' && (
          <AblationMatrixView
            suite={BENCHMARK_SUITE}
            onInspectCase={handleInspectCaseFromMatrix}
          />
        )}

        {activeView === 'architecture' && (
          <ArchitectureView suite={BENCHMARK_SUITE} />
        )}
      </main>
    </div>
  );
}
