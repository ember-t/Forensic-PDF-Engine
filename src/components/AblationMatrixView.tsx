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

  return (
    <div className="space-y-6">
      {/* Top quantitative summary strip */}
      <div className="grid grid-cols-2 gap-px border border-slate-200 bg-slate-200 lg:grid-cols-4">
        <div className="bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Mean Full Engine CER</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-blue-700 tabular-nums">
            {suite.meanFullEngineCer.toFixed(4)}
          </div>
          <div className="mt-1 text-xs text-slate-600">
            -{reductionVsA.toFixed(1)}% vs Base A · -{reductionVsB.toFixed(1)}% vs Base B
          </div>
        </div>
        <div className="bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Species Classification</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {suite.speciesCorrectCount} / {suite.speciesTotalCount}
          </div>
          <div className="mt-1 text-xs text-slate-600">
            {suite.speciesAccuracyPct.toFixed(1)}% exact routing across 4 PDF species
          </div>
        </div>
        <div className="bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Table Structure (TEDS)</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {suite.tableTedsScore.toFixed(4)}
          </div>
          <div className="mt-1 text-xs text-slate-600">
            Case 06 exact 4×3 grid · colspan=2 preserved
          </div>
        </div>
        <div className="bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Hallucination Recall</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-emerald-700 tabular-nums">
            {suite.hallucinationRecall.toFixed(4)}
          </div>
          <div className="mt-1 text-xs text-slate-600">
            100% opaque ink-blot abstention (Case 07)
          </div>
        </div>
      </div>

      {/* Main 7-case measured ablation table */}
      <section className="border border-slate-200 bg-white">
        <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-200 bg-slate-50 px-5 py-3">
          <h2 className="text-sm font-semibold text-slate-900">
            7-Case End-to-End Ablation Matrix (Measured Pure-Rust Output)
          </h2>
          <span className="font-mono text-xs text-slate-500">
            Lower CER / WER is better · Click a case to inspect spans
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                <th className="px-4 py-2.5">Case</th>
                <th className="px-4 py-2.5">Species</th>
                <th className="px-4 py-2.5 text-right">Base A CER</th>
                <th className="px-4 py-2.5 text-right">Base B CER</th>
                <th className="px-4 py-2.5 text-right">Tribunal CER</th>
                <th className="px-4 py-2.5 text-right">Full CER</th>
                <th className="px-4 py-2.5 text-right">Full WER</th>
                <th className="px-4 py-2.5 text-right">Runtime</th>
                <th className="px-4 py-2.5 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {suite.cases.map((row) => (
                <tr key={row.id} className="hover:bg-slate-50/80">
                  <td className="px-4 py-3">
                    <div className="font-medium text-slate-900">
                      {row.caseNumber} · {row.shortTitle}
                    </div>
                    <div className="font-mono text-[11px] text-slate-500">{row.id}</div>
                  </td>
                  <td className="px-4 py-3 font-mono text-slate-700">{row.species}</td>
                  <td className="px-4 py-3 text-right font-mono text-slate-600 tabular-nums">
                    {row.baselineACer.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-slate-600 tabular-nums">
                    {row.baselineBCer.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-slate-700 tabular-nums">
                    {row.tribunalCer.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 text-right font-mono font-semibold text-blue-700 tabular-nums">
                    {row.fullEngineCer.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-slate-700 tabular-nums">
                    {row.fullEngineWer.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-slate-600 tabular-nums">
                    {row.runtimeSeconds.toFixed(1)}s
                  </td>
                  <td className="px-4 py-3 text-right">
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
                <td className="px-4 py-3" colSpan={2}>
                  Macro Mean (7 Adversarial Cases)
                </td>
                <td className="px-4 py-3 text-right font-mono tabular-nums">
                  {suite.meanBaselineACer.toFixed(4)}
                </td>
                <td className="px-4 py-3 text-right font-mono tabular-nums">
                  {suite.meanBaselineBCer.toFixed(4)}
                </td>
                <td className="px-4 py-3 text-right font-mono tabular-nums">
                  {suite.meanTribunalCer.toFixed(4)}
                </td>
                <td className="px-4 py-3 text-right font-mono text-blue-700 tabular-nums">
                  {suite.meanFullEngineCer.toFixed(4)}
                </td>
                <td className="px-4 py-3 text-right font-mono tabular-nums">
                  {suite.meanFullEngineWer.toFixed(4)}
                </td>
                <td className="px-4 py-3 text-right font-mono tabular-nums">
                  343.6s
                </td>
                <td className="px-4 py-3" />
              </tr>
            </tfoot>
          </table>
        </div>
      </section>

      {/* Two-column visual charts: CER Reduction + Case 07 Adversarial Discriminability */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="border border-slate-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">
            Macro Mean CER Ablation Progression
          </h3>
          <p className="mt-1 text-xs text-slate-500">
            Sequential error collapse from single-model raw OCR to closed-loop inverse rendering.
          </p>

          <div className="mt-5 space-y-4">
            {[
              { label: 'Baseline A (Candle TrOCR Raw)', value: suite.meanBaselineACer, barClass: 'bg-slate-400' },
              { label: 'Baseline B (ORT PP-OCRv5 Raw)', value: suite.meanBaselineBCer, barClass: 'bg-slate-600' },
              { label: 'Multi-View Heterogeneous Tribunal', value: suite.meanTribunalCer, barClass: 'bg-blue-500' },
              { label: 'Full Engine (+ Lucky Imaging & Inverse Render)', value: suite.meanFullEngineCer, barClass: 'bg-blue-700' },
            ].map((stage) => {
              const widthPct = Math.max(2, (stage.value / 0.5) * 100);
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
