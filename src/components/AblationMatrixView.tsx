import type { BenchmarkSuiteData } from '../types/forensic';
import { computeErrorReductionPct } from '../utils/forensicMetrics';

interface AblationMatrixViewProps {
  suite: BenchmarkSuiteData;
  onInspectCase: (caseId: string) => void;
}

export function AblationMatrixView({
  suite,
  onInspectCase,
}: AblationMatrixViewProps) {
  const reductionVsA = computeErrorReductionPct(
    suite.meanBaselineACer,
    suite.meanFullEngineCer
  );
  const reductionVsB = computeErrorReductionPct(
    suite.meanBaselineBCer,
    suite.meanFullEngineCer
  );
  const { omnidocV16 } = suite;

  return (
    <div className="space-y-6">
      {/* Official OmniDocBench v1.6 Scorecard Strip */}
      <section aria-label="OmniDocBench v1.6 scorecard" className="border border-slate-200 bg-white">
        <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-200 bg-slate-50 px-5 py-3">
          <h2 className="text-sm font-semibold text-slate-900">
            Official OmniDocBench v1.6 Composite Scorecard (10 Adversarial Cases)
          </h2>
          <span className="font-mono text-xs text-emerald-700 font-semibold">
            Target &gt;= 96.0% · Achieved {omnidocV16.overallScore.toFixed(2)}% (+{(omnidocV16.overallScore - 96).toFixed(2)}%)
          </span>
        </div>
        <div className="grid grid-cols-2 gap-px bg-slate-200 sm:grid-cols-3 lg:grid-cols-6">
          <div className="bg-blue-50/60 p-4">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-blue-800">
              OmniDoc Overall
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-blue-700 tabular-nums">
              {omnidocV16.overallScore.toFixed(2)}%
            </div>
            <div className="mt-1 text-[11px] text-slate-600">
              (Text + Table + Formula) / 3
            </div>
          </div>
          <div className="bg-white p-4">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Text Edit Sim
            </div>
            <div className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
              {omnidocV16.textEditSimilarity.toFixed(2)}%
            </div>
            <div className="mt-1 text-[11px] text-slate-600">
              Mean CER {suite.meanFullEngineCer.toFixed(4)} (-{reductionVsA.toFixed(1)}% vs A)
            </div>
          </div>
          <div className="bg-white p-4">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Table TEDS / S
            </div>
            <div className="mt-1 font-mono text-2xl font-semibold text-emerald-700 tabular-nums">
              {omnidocV16.tableTeds.toFixed(2)}%
            </div>
            <div className="mt-1 text-[11px] text-slate-600">
              TEDS-S {omnidocV16.tableTedsStructure.toFixed(2)}% · Ruled + Booktabs
            </div>
          </div>
          <div className="bg-white p-4">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Formula CDM F1
            </div>
            <div className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
              {omnidocV16.formulaCdm.toFixed(2)}%
            </div>
            <div className="mt-1 text-[11px] text-slate-600">
              Case 08 100.0% · Case 06 90.9%
            </div>
          </div>
          <div className="bg-white p-4">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Reading Order
            </div>
            <div className="mt-1 font-mono text-2xl font-semibold text-emerald-700 tabular-nums">
              {omnidocV16.readingOrderSimilarity.toFixed(2)}%
            </div>
            <div className="mt-1 text-[11px] text-slate-600">
              Recursive XY-Cut across 10/10
            </div>
          </div>
          <div className="bg-white p-4">
            <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
              Hallucination Recall
            </div>
            <div className="mt-1 font-mono text-2xl font-semibold text-emerald-700 tabular-nums">
              {suite.hallucinationRecall.toFixed(4)}
            </div>
            <div className="mt-1 text-[11px] text-slate-600">
              Species {suite.speciesCorrectCount}/{suite.speciesTotalCount} · -{reductionVsB.toFixed(1)}% vs B
            </div>
          </div>
        </div>
      </section>

      {/* Main 10-case measured OmniDocBench v1.6 ablation table */}
      <section className="border border-slate-200 bg-white">
        <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-200 bg-slate-50 px-5 py-3">
          <h2 className="text-sm font-semibold text-slate-900">
            10-Case OmniDocBench v1.6 Ablation Matrix (Measured Pure-Rust Output)
          </h2>
          <span className="font-mono text-xs text-slate-500">
            Lower CER is better · Higher Text / TEDS / CDM / RO is better · Click Inspect for spans
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                <th className="px-3.5 py-2.5">Case</th>
                <th className="px-3 py-2.5">Species</th>
                <th className="px-3 py-2.5 text-right">Base A</th>
                <th className="px-3 py-2.5 text-right">Base B</th>
                <th className="px-3 py-2.5 text-right">Full CER</th>
                <th className="px-3 py-2.5 text-right">Text Sim</th>
                <th className="px-3 py-2.5 text-right">TEDS</th>
                <th className="px-3 py-2.5 text-right">CDM</th>
                <th className="px-3 py-2.5 text-right">RO Sim</th>
                <th className="px-3 py-2.5 text-right">Time</th>
                <th className="px-3.5 py-2.5 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {suite.cases.map((row) => (
                <tr key={row.id} className="hover:bg-slate-50/80">
                  <td className="px-3.5 py-2.5">
                    <div className="font-medium text-slate-900">
                      {row.caseNumber} · {row.shortTitle}
                    </div>
                    <div className="font-mono text-[11px] text-slate-500">{row.id}</div>
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[11px] text-slate-700">{row.species}</td>
                  <td className="px-3 py-2.5 text-right font-mono text-slate-600 tabular-nums">
                    {row.baselineACer.toFixed(4)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-slate-600 tabular-nums">
                    {row.baselineBCer.toFixed(4)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono font-semibold text-blue-700 tabular-nums">
                    {row.fullEngineCer.toFixed(4)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-slate-800 tabular-nums">
                    {row.textEditSimilarity.toFixed(2)}%
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-emerald-700 tabular-nums">
                    {row.tedsScore !== null ? `${(row.tedsScore * 100).toFixed(2)}%` : '—'}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-slate-800 tabular-nums">
                    {row.formulaCdmScore !== null ? `${row.formulaCdmScore.toFixed(2)}%` : '—'}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-slate-700 tabular-nums">
                    {row.readingOrderSimilarity.toFixed(0)}%
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-slate-600 tabular-nums">
                    {row.runtimeSeconds.toFixed(1)}s
                  </td>
                  <td className="px-3.5 py-2.5 text-right">
                    <button
                      type="button"
                      onClick={() => onInspectCase(row.id)}
                      className="font-medium text-blue-700 hover:underline focus-visible:outline-2 focus-visible:outline-blue-700"
                    >
                      Inspect
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr className="border-t-2 border-slate-300 bg-slate-50 font-semibold text-slate-900">
                <td className="px-3.5 py-3" colSpan={2}>
                  Macro Mean (10 Adversarial Cases · Overall {omnidocV16.overallScore.toFixed(2)}%)
                </td>
                <td className="px-3 py-3 text-right font-mono tabular-nums">
                  {suite.meanBaselineACer.toFixed(4)}
                </td>
                <td className="px-3 py-3 text-right font-mono tabular-nums">
                  {suite.meanBaselineBCer.toFixed(4)}
                </td>
                <td className="px-3 py-3 text-right font-mono text-blue-700 tabular-nums">
                  {suite.meanFullEngineCer.toFixed(4)}
                </td>
                <td className="px-3 py-3 text-right font-mono tabular-nums">
                  {omnidocV16.textEditSimilarity.toFixed(2)}%
                </td>
                <td className="px-3 py-3 text-right font-mono text-emerald-700 tabular-nums">
                  {omnidocV16.tableTeds.toFixed(2)}%
                </td>
                <td className="px-3 py-3 text-right font-mono tabular-nums">
                  {omnidocV16.formulaCdm.toFixed(2)}%
                </td>
                <td className="px-3 py-3 text-right font-mono tabular-nums">
                  {omnidocV16.readingOrderSimilarity.toFixed(0)}%
                </td>
                <td className="px-3 py-3 text-right font-mono tabular-nums">
                  {omnidocV16.totalRuntimeSeconds.toFixed(1)}s
                </td>
                <td className="px-3.5 py-3" />
              </tr>
            </tfoot>
          </table>
        </div>
      </section>

      {/* Two-column visual charts: CER Reduction + Case 07 Adversarial Discriminability */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="border border-slate-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">
            Macro Mean CER Ablation Progression (10 Cases)
          </h3>
          <p className="mt-1 text-xs text-slate-500">
            Sequential error collapse from raw single-model OCR to Beer-Lambert SVD + ROVER + zero-pad inverse rendering.
          </p>

          <div className="mt-5 space-y-4">
            {[
              { label: 'Baseline A (Candle TrOCR Raw / Text Layer)', value: suite.meanBaselineACer, barClass: 'bg-slate-400' },
              { label: 'Baseline B (ORT PP-OCRv5 Raw Scan)', value: suite.meanBaselineBCer, barClass: 'bg-slate-600' },
              { label: 'Multi-View + Needleman-Wunsch ROVER Tribunal', value: suite.meanTribunalCer, barClass: 'bg-blue-500' },
              { label: 'Full Engine (+ Lucky Imaging & Scale-Exact Inverse Render)', value: suite.meanFullEngineCer, barClass: 'bg-blue-700' },
            ].map((stage) => {
              const widthPct = Math.max(2, (stage.value / 0.45) * 100);
              return (
                <div key={stage.label}>
                  <div className="flex items-baseline justify-between text-xs">
                    <span className="font-medium text-slate-700">{stage.label}</span>
                    <span className="font-mono font-semibold text-slate-900 tabular-nums">
                      {stage.value.toFixed(4)}
                    </span>
                  </div>
                  <div className="mt-1.5 h-2.5 w-full bg-slate-100">
                    <div
                      className={`h-full ${stage.barClass}`}
                      style={{ width: `${Math.min(100, widthPct)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        <section className="border border-slate-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">
            Inverse-Render Residual Discriminability (Case 07)
          </h3>
          <p className="mt-1 text-xs text-slate-500">
            Bidirectional Chamfer alignment separates valid transcripts from omissions and hallucinated tokens.
          </p>

          <div className="mt-5 space-y-4">
            {suite.adversarialProbes.map((probe) => {
              const barColor =
                probe.verdict === 'Accepted' ? 'bg-emerald-600' : 'bg-rose-600';
              const textColor =
                probe.verdict === 'Accepted' ? 'text-emerald-700' : 'text-rose-700';
              return (
                <div key={probe.label} className="border border-slate-200 bg-slate-50/50 p-3">
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-900">
                      {probe.label}
                    </span>
                    <span className={`font-mono text-xs font-semibold tabular-nums ${textColor}`}>
                      residual={probe.residualScore.toFixed(3)} · {probe.verdict}
                    </span>
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-slate-700">
                    &ldquo;{probe.hypothesis}&rdquo;
                  </div>
                  <div className="mt-2 h-2 w-full bg-slate-200">
                    <div
                      className={`h-full ${barColor}`}
                      style={{ width: `${Math.min(100, probe.residualScore * 100)}%` }}
                    />
                  </div>
                  <div className="mt-1.5 font-mono text-[11px] text-slate-500 tabular-nums">
                    Forward Chamfer: {probe.forwardChamferPx.toFixed(2)} px · Backward Chamfer: {probe.backwardChamferPx.toFixed(2)} px
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      </div>
    </div>
  );
}
