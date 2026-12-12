import { AlertTriangle, CheckCircle2, RefreshCw } from 'lucide-react';
import type { ForensicSpanRecord } from '../types/forensic';
import { classifyResidualSeverity } from '../utils/forensicMetrics';

interface SpanDetailPanelProps {
  span: ForensicSpanRecord | null;
}

export function SpanDetailPanel({ span }: SpanDetailPanelProps) {
  if (!span) {
    return (
      <div className="flex h-full min-h-[260px] flex-col items-center justify-center p-6 text-center text-sm text-slate-500">
        Select a span from the page viewport or ledger to inspect dual-model provenance and inverse-render residuals.
      </div>
    );
  }

  const severity = classifyResidualSeverity(
    span.renderResidualScore,
    span.obliterationRatio
  );

  const statusMeta =
    span.auditStatus === 'NeedsHumanReview'
      ? {
          icon: AlertTriangle,
          label: 'NeedsHumanReview',
          colorClass: 'text-rose-700',
        }
      : span.auditStatus === 'Corrected'
        ? {
            icon: RefreshCw,
            label: 'Corrected',
            colorClass: 'text-amber-700',
          }
        : {
            icon: CheckCircle2,
            label: 'Verified',
            colorClass: 'text-emerald-700',
          };

  const StatusIcon = statusMeta.icon;

  return (
    <div className="divide-y divide-slate-200 text-sm">
      {/* Header & explicit status */}
      <div className="p-4">
        <div className="flex items-start justify-between gap-3">
          <div>
            <div className="font-mono text-xs font-semibold text-slate-900">
              {span.id}
            </div>
            <div className="mt-0.5 text-xs text-slate-500">
              Page {span.pageIndex + 1} · {span.kind} · {span.extractionPath}
            </div>
          </div>
          <div className={`inline-flex items-center gap-1.5 text-xs font-semibold ${statusMeta.colorClass}`}>
            <StatusIcon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{statusMeta.label}</span>
          </div>
        </div>

        <div className="mt-3 border border-slate-200 bg-slate-50 px-3 py-2.5 font-mono text-xs text-slate-900 break-words">
          {span.content}
        </div>

        {span.auditStatus === 'NeedsHumanReview' && (
          <div
            role="alert"
            className="mt-3 border border-rose-300 bg-rose-50 px-3 py-2.5 text-xs text-rose-900"
          >
            <div className="font-semibold text-rose-800">
              Zero-Silent-Hallucination Gate Triggered
            </div>
            <p className="mt-1 leading-relaxed text-rose-800/90">
              Engine abstained from fabricating text over opaque ink occlusion (obliteration{' '}
              <span className="font-mono tabular-nums">{(span.obliterationRatio * 100).toFixed(1)}%</span>,{' '}
              ΔV <span className="font-mono tabular-nums">{span.visualGroundingDelta.toFixed(3)}</span>).
              Exact normalized crop preserved for human sign-off.
            </p>
          </div>
        )}
      </div>

      {/* Quantitative forensic telemetry grid */}
      <div className="grid grid-cols-2 divide-x divide-y divide-slate-200 bg-white">
        <div className="p-3">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
            Render Residual
          </div>
          <div
            className={`mt-1 font-mono text-base font-semibold tabular-nums ${
              severity === 'critical'
                ? 'text-rose-700'
                : severity === 'marginal'
                  ? 'text-amber-700'
                  : 'text-slate-900'
            }`}
          >
            {span.renderResidualScore.toFixed(3)}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            Round {span.retryRounds} / 3 · {severity}
          </div>
        </div>

        <div className="p-3">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
            Visual Grounding ΔV
          </div>
          <div className="mt-1 font-mono text-base font-semibold text-slate-900 tabular-nums">
            {span.visualGroundingDelta.toFixed(3)}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            Counterfactual mask delta
          </div>
        </div>

        <div className="p-3">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
            Consensus Entropy H
          </div>
          <div className="mt-1 font-mono text-base font-semibold text-slate-900 tabular-nums">
            {span.consensusEntropy.toFixed(3)}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            Myers Diff A vs B divergence
          </div>
        </div>

        <div className="p-3">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
            BBox Norm [x,y,w,h]
          </div>
          <div className="mt-1 font-mono text-[11px] font-medium text-slate-800 tabular-nums">
            {span.bboxNorm.x.toFixed(2)}, {span.bboxNorm.y.toFixed(2)}, {span.bboxNorm.w.toFixed(2)}, {span.bboxNorm.h.toFixed(2)}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            Obliteration {(span.obliterationRatio * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      {/* Dual-Model Heterogeneous Tribunal comparison */}
      <div className="space-y-2.5 p-4">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
          Heterogeneous Tribunal Hypotheses
        </h3>
        <div className="space-y-2">
          <div className="border border-slate-200 bg-slate-50/70 px-3 py-2">
            <div className="text-[11px] font-medium text-slate-500">
              Model A · Candle ViT+BART (TrOCR)
            </div>
            <div className="mt-0.5 font-mono text-xs text-slate-800 break-words">
              {span.modelAText}
            </div>
          </div>
          <div className="border border-slate-200 bg-slate-50/70 px-3 py-2">
            <div className="text-[11px] font-medium text-slate-500">
              Model B · ONNX Runtime (PP-OCRv5)
            </div>
            <div className="mt-0.5 font-mono text-xs text-slate-800 break-words">
              {span.modelBText}
            </div>
          </div>
        </div>
      </div>

      {/* Audit note */}
      <div className="p-4">
        <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
          Provenance Audit Note
        </div>
        <p className="mt-1.5 text-xs leading-relaxed text-slate-700">
          {span.notes}
        </p>
        {span.tableCell && (
          <div className="mt-2 font-mono text-[11px] text-slate-600 tabular-nums">
            Grid Cell: row={span.tableCell.row} · col={span.tableCell.col} · rowspan={span.tableCell.rowspan} · colspan={span.tableCell.colspan}
          </div>
        )}
      </div>
    </div>
  );
}
