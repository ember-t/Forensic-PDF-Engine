import { useState } from 'react';
import type {
  BenchmarkCaseRecord,
  ForensicSpanRecord,
  PhysicalLayerMode,
} from '../types/forensic';

interface PageForensicCanvasProps {
  activeCase: BenchmarkCaseRecord;
  visibleSpans: ForensicSpanRecord[];
  selectedSpanId: string | null;
  onSelectSpan: (spanId: string) => void;
  layerMode: PhysicalLayerMode;
  onChangeLayerMode: (mode: PhysicalLayerMode) => void;
}

const LAYER_MODES: { id: PhysicalLayerMode; label: string; description: string }[] = [
  { id: 'Raw', label: 'Raw Degraded', description: 'Original degraded scan / poisoned container substrate' },
  { id: 'DeStamp', label: 'View_DeStamp', description: 'Beer-Lambert 3×3 SVD + 2×2 NNLS hue-agnostic stain unmixing' },
  { id: 'IllumNorm', label: 'View_IllumNorm', description: 'Local illumination normalization & background strip' },
  { id: 'ResidualHeatmap', label: 'Residual Heatmap', description: 'Zero-pad scale-exact bidirectional Chamfer residual overlay' },
];

const VIEWBOX_W = 800;
const VIEWBOX_H = 560;

function statusStrokeColor(status: ForensicSpanRecord['auditStatus']): string {
  if (status === 'NeedsHumanReview') return '#be123c';
  if (status === 'Corrected') return '#b45309';
  return '#1d4ed8';
}

function statusFillColor(status: ForensicSpanRecord['auditStatus'], selected: boolean): string {
  if (status === 'NeedsHumanReview') {
    return selected ? 'rgba(190, 18, 60, 0.18)' : 'rgba(190, 18, 60, 0.10)';
  }
  if (status === 'Corrected') {
    return selected ? 'rgba(180, 83, 9, 0.16)' : 'rgba(180, 83, 9, 0.08)';
  }
  return selected ? 'rgba(29, 78, 216, 0.14)' : 'rgba(29, 78, 216, 0.05)';
}

export function PageForensicCanvas({
  activeCase,
  visibleSpans,
  selectedSpanId,
  onSelectSpan,
  layerMode,
  onChangeLayerMode,
}: PageForensicCanvasProps) {
  const [cursorNorm, setCursorNorm] = useState<{ x: number; y: number } | null>(null);

  const paperFill =
    layerMode === 'Raw'
      ? activeCase.caseNumber === '01' ||
        activeCase.caseNumber === '04' ||
        activeCase.caseNumber === '10'
        ? '#f4ecd8'
        : '#f8f6f0'
      : layerMode === 'DeStamp'
        ? '#fafaf9'
        : layerMode === 'IllumNorm'
          ? '#ffffff'
          : '#0f172a';

  const isDarkHeatmap = layerMode === 'ResidualHeatmap';
  const inkColor = isDarkHeatmap ? '#e2e8f0' : '#0f172a';

  const handleMouseMove = (event: React.MouseEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    const nx = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
    setCursorNorm({ x: nx, y: ny });
  };

  const activeLayerMeta = LAYER_MODES.find((m) => m.id === layerMode)!;

  return (
    <section
      aria-label="Forensic page reconstruction viewport"
      className="flex flex-col border border-slate-200 bg-white"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50 px-3 py-2">
        <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Physical view layers">
          {LAYER_MODES.map((mode) => {
            const active = layerMode === mode.id;
            return (
              <button
                key={mode.id}
                type="button"
                aria-pressed={active}
                onClick={() => onChangeLayerMode(mode.id)}
                className={`rounded px-2 py-1 text-[11px] font-medium whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-blue-700 ${
                  active
                    ? 'bg-blue-700 text-white'
                    : 'text-slate-700 hover:bg-slate-200/70'
                }`}
              >
                {mode.label}
              </button>
            );
          })}
        </div>

        <div className="font-mono text-[11px] text-slate-600 tabular-nums whitespace-nowrap">
          {cursorNorm
            ? `x=${cursorNorm.x.toFixed(3)} · y=${cursorNorm.y.toFixed(3)}`
            : `case=${activeCase.caseNumber} · ${activeCase.species}`}
        </div>
      </div>

      <div className="relative bg-slate-100/70 p-4">
        <div className="mx-auto max-w-[760px] border border-slate-300 bg-white">
          <svg
            data-testid="forensic-svg-canvas"
            data-layer-mode={layerMode}
            viewBox={`0 0 ${VIEWBOX_W} ${VIEWBOX_H}`}
            className="block h-auto w-full select-none"
            role="img"
            aria-label={`${activeCase.title} in ${activeLayerMeta.label} mode`}
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setCursorNorm(null)}
          >
            <defs>
              <linearGradient id="mrcShadowGrad" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0%" stopColor="#645743" stopOpacity="0.52" />
                <stop offset="48%" stopColor="#b09c7b" stopOpacity="0.22" />
                <stop offset="100%" stopColor="#3f3629" stopOpacity="0.48" />
              </linearGradient>
              <linearGradient id="spineShadowGrad" x1="0" y1="0" x2="1" y2="0">
                <stop offset="0%" stopColor="#473c2d" stopOpacity="0.55" />
                <stop offset="14%" stopColor="#7a6850" stopOpacity="0.14" />
                <stop offset="100%" stopColor="#ffffff" stopOpacity="0" />
              </linearGradient>
              <pattern id="calibrationGrid" width="40" height="40" patternUnits="userSpaceOnUse">
                <path
                  d="M 40 0 L 0 0 0 40"
                  fill="none"
                  stroke={isDarkHeatmap ? '#1e293b' : '#e2e8f0'}
                  strokeWidth="0.75"
                />
              </pattern>
            </defs>

            {/* Calibrated paper background */}
            <rect x="0" y="0" width={VIEWBOX_W} height={VIEWBOX_H} fill={paperFill} />
            <rect x="0" y="0" width={VIEWBOX_W} height={VIEWBOX_H} fill="url(#calibrationGrid)" opacity={isDarkHeatmap ? 0.8 : 0.45} />

            {/* Case-specific physical degradations shown in Raw mode (and partially stripped in DeStamp / IllumNorm) */}
            {activeCase.caseNumber === '01' && layerMode === 'Raw' && (
              <g aria-hidden="true">
                <polygon points="0,0 560,0 260,560 0,560" fill="url(#mrcShadowGrad)" />
                <rect x="0" y="0" width={VIEWBOX_W} height={VIEWBOX_H} fill="#8c7a5b" opacity="0.16" />
              </g>
            )}

            {activeCase.caseNumber === '02' && layerMode === 'Raw' && (
              <g aria-hidden="true" opacity="0.24">
                <text x="64" y="54" fontFamily="IBM Plex Mono, monospace" fontSize="11" fill="#991b1b">
                  POISONED CMAP STREAM: PBASVQRAGVNY SVYVAT :: 0x8F 0xE2 0x19 (QUARANTINED)
                </text>
              </g>
            )}

            {activeCase.caseNumber === '03' && (
              <g aria-hidden="true" opacity={isDarkHeatmap ? 0.3 : 0.22}>
                <path
                  d="M 60 515 C 190 485, 310 535, 450 505 S 640 520, 740 495"
                  fill="none"
                  stroke="#1d4ed8"
                  strokeWidth="1.2"
                  strokeDasharray="4 4"
                />
                <text x="64" y="534" fontFamily="IBM Plex Mono, monospace" fontSize="10" fill="#1d4ed8">
                  72 VECTOR FILL PATHS -&gt; 25 CANONICAL SHA-256 GLYPH CLUSTERS (600 DPI)
                </text>
              </g>
            )}

            {activeCase.caseNumber === '04' && (
              <g aria-hidden="true">
                {layerMode === 'Raw' && (
                  <>
                    <rect x="0" y="0" width={VIEWBOX_W} height={VIEWBOX_H} fill="url(#spineShadowGrad)" />
                    {/* Verso bleed-through faint mirror text */}
                    <text
                      x="510"
                      y="245"
                      fontFamily="IBM Plex Mono, monospace"
                      fontSize="15"
                      fill="#78716c"
                      opacity="0.16"
                      transform="scale(-1, 1) translate(-960, 0)"
                    >
                      TREASURY ARCHIVE VERSO COPY 1994
                    </text>
                    {/* Heavy crimson circular official stamp overlapping spans */}
                    <g transform="translate(470, 275) rotate(-11)" opacity="0.72">
                      <circle cx="0" cy="0" r="102" fill="none" stroke="#dc2626" strokeWidth="6" />
                      <circle cx="0" cy="0" r="90" fill="none" stroke="#dc2626" strokeWidth="2" />
                      <text
                        x="0"
                        y="-46"
                        textAnchor="middle"
                        fontFamily="IBM Plex Sans, sans-serif"
                        fontSize="13"
                        fontWeight="700"
                        fill="#dc2626"
                      >
                        OFFICIAL CUSTOMS SEAL
                      </text>
                      <text
                        x="0"
                        y="6"
                        textAnchor="middle"
                        fontFamily="IBM Plex Mono, monospace"
                        fontSize="18"
                        fontWeight="700"
                        fill="#dc2626"
                      >
                        APPROVED · 2026
                      </text>
                      <text
                        x="0"
                        y="56"
                        textAnchor="middle"
                        fontFamily="IBM Plex Sans, sans-serif"
                        fontSize="11"
                        fontWeight="600"
                        fill="#dc2626"
                      >
                        AUDIT DIVISION NO. 4
                      </text>
                    </g>
                  </>
                )}
                {layerMode === 'DeStamp' && (
                  <g transform="translate(470, 275) rotate(-11)" opacity="0.11">
                    <circle cx="0" cy="0" r="102" fill="none" stroke="#94a3b8" strokeWidth="2" strokeDasharray="5 5" />
                  </g>
                )}
              </g>
            )}

            {activeCase.caseNumber === '05' && layerMode === 'Raw' && (
              <g aria-hidden="true" opacity="0.28">
                {[110, 195, 290, 410, 520, 645, 710].map((cx, i) => (
                  <circle key={cx} cx={cx} cy={90 + ((i * 67) % 390)} r="1.8" fill="#475569" />
                ))}
                <text x="64" y="532" fontFamily="IBM Plex Mono, monospace" fontSize="10" fill="#475569">
                  RAW SCAN: 19.64 dB PSNR -&gt; LUCKY IMAGING 2x PROTOTYPE FUSION: 27.40 dB (+7.77 dB)
                </text>
              </g>
            )}

            {activeCase.caseNumber === '06' && (
              <g aria-hidden="true">
                {/* 4x3 table grid lines including merged colspan=2 header */}
                <rect
                  x={0.08 * VIEWBOX_W}
                  y={0.14 * VIEWBOX_H}
                  width={0.84 * VIEWBOX_W}
                  height={0.34 * VIEWBOX_H}
                  fill="none"
                  stroke={isDarkHeatmap ? '#38bdf8' : '#334155'}
                  strokeWidth="1.5"
                />
                {/* Horizontal row lines */}
                {[0.23, 0.315, 0.4].map((ry) => (
                  <line
                    key={ry}
                    x1={0.08 * VIEWBOX_W}
                    y1={ry * VIEWBOX_H}
                    x2={0.92 * VIEWBOX_W}
                    y2={ry * VIEWBOX_H}
                    stroke={isDarkHeatmap ? '#38bdf8' : '#475569'}
                    strokeWidth="1"
                  />
                ))}
                {/* Col 1 full vertical divider */}
                <line
                  x1={0.36 * VIEWBOX_W}
                  y1={0.14 * VIEWBOX_H}
                  x2={0.36 * VIEWBOX_W}
                  y2={0.48 * VIEWBOX_H}
                  stroke={isDarkHeatmap ? '#38bdf8' : '#475569'}
                  strokeWidth="1"
                />
                {/* Col 2 starts below merged row 0 (colspan=2) */}
                <line
                  x1={0.64 * VIEWBOX_W}
                  y1={0.23 * VIEWBOX_H}
                  x2={0.64 * VIEWBOX_W}
                  y2={0.48 * VIEWBOX_H}
                  stroke={isDarkHeatmap ? '#38bdf8' : '#475569'}
                  strokeWidth="1"
                />
                {/* Remaining rows placeholder cells */}
                <text x={0.1 * VIEWBOX_W} y={0.37 * VIEWBOX_H} fontFamily="IBM Plex Mono, monospace" fontSize="12" fill={inkColor} opacity="0.72">
                  Q2 REVENUE
                </text>
                <text x={0.38 * VIEWBOX_W} y={0.37 * VIEWBOX_H} fontFamily="IBM Plex Mono, monospace" fontSize="12" fill={inkColor} opacity="0.72">
                  $468,900
                </text>
                <text x={0.66 * VIEWBOX_W} y={0.37 * VIEWBOX_H} fontFamily="IBM Plex Mono, monospace" fontSize="12" fill={inkColor} opacity="0.72">
                  +13.7%
                </text>
                <text x={0.1 * VIEWBOX_W} y={0.45 * VIEWBOX_H} fontFamily="IBM Plex Mono, monospace" fontSize="12" fill={inkColor} opacity="0.72">
                  TOTAL AUDITED
                </text>
                <text x={0.38 * VIEWBOX_W} y={0.45 * VIEWBOX_H} fontFamily="IBM Plex Mono, monospace" fontSize="12" fill={inkColor} opacity="0.72">
                  $881,400
                </text>
                <text x={0.66 * VIEWBOX_W} y={0.45 * VIEWBOX_H} fontFamily="IBM Plex Mono, monospace" fontSize="12" fill={inkColor} opacity="0.72">
                  TEDS 100.0%
                </text>
              </g>
            )}

            {/* Case 08: Two-Column Academic Paper Recursive XY-Cut Gutter */}
            {activeCase.caseNumber === '08' && (
              <g aria-hidden="true">
                {/* Horizontal XY-Cut split below full-width title */}
                <line
                  x1={0.05 * VIEWBOX_W}
                  y1={0.155 * VIEWBOX_H}
                  x2={0.95 * VIEWBOX_W}
                  y2={0.155 * VIEWBOX_H}
                  stroke={isDarkHeatmap ? '#38bdf8' : '#2563eb'}
                  strokeWidth="1"
                  strokeDasharray="6 4"
                  opacity="0.55"
                />
                {/* Vertical XY-Cut column gutter separating left & right columns */}
                <rect
                  x={0.475 * VIEWBOX_W}
                  y={0.165 * VIEWBOX_H}
                  width={0.05 * VIEWBOX_W}
                  height={0.66 * VIEWBOX_H}
                  fill={isDarkHeatmap ? 'rgba(56,189,248,0.08)' : 'rgba(37,99,235,0.05)'}
                />
                <line
                  x1={0.5 * VIEWBOX_W}
                  y1={0.165 * VIEWBOX_H}
                  x2={0.5 * VIEWBOX_W}
                  y2={0.825 * VIEWBOX_H}
                  stroke={isDarkHeatmap ? '#38bdf8' : '#2563eb'}
                  strokeWidth="1"
                  strokeDasharray="4 4"
                  opacity="0.65"
                />
                <text
                  x={0.06 * VIEWBOX_W}
                  y={0.89 * VIEWBOX_H}
                  fontFamily="IBM Plex Mono, monospace"
                  fontSize="10"
                  fill={isDarkHeatmap ? '#94a3b8' : '#475569'}
                >
                  RECURSIVE XY-CUT: BANNER -&gt; COL-1 (6 SPANS) -&gt; COL-2 (6 SPANS) · RO SIM 100.00% · FORMULA TOKEN F1 100.00%
                </text>
              </g>
            )}

            {/* Case 09: Academic Booktabs Three-Line Table (ZERO vertical rules) */}
            {activeCase.caseNumber === '09' && (
              <g aria-hidden="true">
                {/* Heavy toprule */}
                <line
                  x1={0.08 * VIEWBOX_W}
                  y1={0.205 * VIEWBOX_H}
                  x2={0.92 * VIEWBOX_W}
                  y2={0.205 * VIEWBOX_H}
                  stroke={isDarkHeatmap ? '#38bdf8' : '#0f172a'}
                  strokeWidth="2.8"
                />
                {/* Medium midrule below header */}
                <line
                  x1={0.08 * VIEWBOX_W}
                  y1={0.332 * VIEWBOX_H}
                  x2={0.92 * VIEWBOX_W}
                  y2={0.332 * VIEWBOX_H}
                  stroke={isDarkHeatmap ? '#38bdf8' : '#334155'}
                  strokeWidth="1.5"
                />
                {/* Heavy bottomrule */}
                <line
                  x1={0.08 * VIEWBOX_W}
                  y1={0.745 * VIEWBOX_H}
                  x2={0.92 * VIEWBOX_W}
                  y2={0.745 * VIEWBOX_H}
                  stroke={isDarkHeatmap ? '#38bdf8' : '#0f172a'}
                  strokeWidth="2.8"
                />
                {/* Subtle dashed R*-Tree whitespace rivers (zero ink vertical rules) */}
                {[0.35, 0.64].map((rx) => (
                  <line
                    key={rx}
                    x1={rx * VIEWBOX_W}
                    y1={0.335 * VIEWBOX_H}
                    x2={rx * VIEWBOX_W}
                    y2={0.74 * VIEWBOX_H}
                    stroke={isDarkHeatmap ? '#34d399' : '#0284c7'}
                    strokeWidth="1"
                    strokeDasharray="3 4"
                    opacity="0.45"
                  />
                ))}
                <text
                  x={0.08 * VIEWBOX_W}
                  y={0.84 * VIEWBOX_H}
                  fontFamily="IBM Plex Mono, monospace"
                  fontSize="10"
                  fill={isDarkHeatmap ? '#94a3b8' : '#475569'}
                >
                  BOOKTABS 3-LINE (0 VERTICAL RULES) · R*-TREE RIVERS + INK BRIDGE COLSPAN=2 · TEDS 100.00%
                </text>
              </g>
            )}

            {/* Case 10: Dual Unseen Violet + Teal Watermarks & -6.2° Skew */}
            {activeCase.caseNumber === '10' && (
              <g aria-hidden="true">
                {layerMode === 'Raw' && (
                  <>
                    <rect x="0" y="0" width={VIEWBOX_W} height={VIEWBOX_H} fill="url(#spineShadowGrad)" />
                    {/* Diagonal Violet Security Watermark Bands */}
                    <g transform="translate(360, 260) rotate(-24)" opacity="0.34">
                      <rect x="-320" y="-76" width="640" height="32" fill="#7c3aed" />
                      <rect x="-320" y="48" width="640" height="28" fill="#7c3aed" />
                      <text
                        x="0"
                        y="-55"
                        textAnchor="middle"
                        fontFamily="IBM Plex Sans, sans-serif"
                        fontSize="16"
                        fontWeight="700"
                        fill="#ffffff"
                        letterSpacing="4"
                      >
                        CONFIDENTIAL ARCHIVAL COPY · VIOLET BAND
                      </text>
                    </g>
                    {/* Teal Circular Security Seal intersecting balance */}
                    <g transform="translate(520, 310) rotate(9)" opacity="0.62">
                      <circle cx="0" cy="0" r="92" fill="none" stroke="#0d9488" strokeWidth="5.5" />
                      <circle cx="0" cy="0" r="80" fill="none" stroke="#0d9488" strokeWidth="1.8" />
                      <text
                        x="0"
                        y="-36"
                        textAnchor="middle"
                        fontFamily="IBM Plex Sans, sans-serif"
                        fontSize="12"
                        fontWeight="700"
                        fill="#0f766e"
                      >
                        TEAL SECURITY SEAL
                      </text>
                      <text
                        x="0"
                        y="6"
                        textAnchor="middle"
                        fontFamily="IBM Plex Mono, monospace"
                        fontSize="16"
                        fontWeight="700"
                        fill="#0f766e"
                      >
                        VERIFIED · -6.2°
                      </text>
                    </g>
                  </>
                )}
                {layerMode === 'DeStamp' && (
                  <g opacity="0.16">
                    <circle cx="520" cy="310" r="92" fill="none" stroke="#94a3b8" strokeWidth="1.5" strokeDasharray="4 4" />
                    <text
                      x="80"
                      y="490"
                      fontFamily="IBM Plex Mono, monospace"
                      fontSize="10"
                      fill="#0f766e"
                    >
                      BEER-LAMBERT 3×3 SVD + 2×2 NNLS UNMIXED (STAIN 0.702 -&gt; 0.000) · DEWARPED -6.10° / +11.0px
                    </text>
                  </g>
                )}
              </g>
            )}

            {/* Render each forensic span & interactive bounding box */}
            {activeCase.spans.map((span) => {
              const x = span.bboxNorm.x * VIEWBOX_W;
              const y = span.bboxNorm.y * VIEWBOX_H;
              const w = span.bboxNorm.w * VIEWBOX_W;
              const h = span.bboxNorm.h * VIEWBOX_H;
              const isVisible = visibleSpans.some((s) => s.id === span.id);
              const isSelected = selectedSpanId === span.id;
              const isObliterated = span.auditStatus === 'NeedsHumanReview';
              const stroke = isDarkHeatmap
                ? isObliterated
                  ? '#fb7185'
                  : span.renderResidualScore > 0.27
                    ? '#fbbf24'
                    : '#34d399'
                : statusStrokeColor(span.auditStatus);

              const skewTransform =
                activeCase.caseNumber === '04' && layerMode === 'Raw'
                  ? `rotate(-1.38 ${x} ${y})`
                  : activeCase.caseNumber === '10' && layerMode === 'Raw'
                    ? `rotate(-5.2 ${VIEWBOX_W / 2} ${VIEWBOX_H / 2})`
                    : undefined;

              return (
                <g
                  key={span.id}
                  transform={skewTransform}
                  opacity={isVisible ? 1 : 0.2}
                >
                  {/* Simulated document text or opaque black ink blot */}
                  {isObliterated ? (
                    <g>
                      <rect
                        x={x + 2}
                        y={y + 4}
                        width={w - 4}
                        height={h - 8}
                        rx="4"
                        fill={isDarkHeatmap ? '#be123c' : '#09090b'}
                        opacity={isDarkHeatmap ? 0.55 : 0.94}
                      />
                      <text
                        x={x + 14}
                        y={y + h / 2 + 4}
                        fontFamily="IBM Plex Mono, monospace"
                        fontSize="11"
                        fontWeight="600"
                        fill="#fecdd3"
                      >
                        OPAQUE INK OBLITERATION (99.0%) · ABSTAINED
                      </text>
                    </g>
                  ) : (
                    <>
                      {isDarkHeatmap && (
                        <text
                          x={x + 10}
                          y={y + h * 0.68}
                          fontFamily="IBM Plex Mono, monospace"
                          fontSize={span.kind === 'TableCell' ? 12 : 14}
                          fontWeight="600"
                          fill="#34d399"
                          opacity="0.9"
                        >
                          {span.content}
                        </text>
                      )}
                      {!isDarkHeatmap && (
                        <text
                          x={x + 10}
                          y={y + h * 0.68}
                          fontFamily="IBM Plex Mono, monospace"
                          fontSize={span.kind === 'TableCell' ? 12 : 14}
                          fontWeight="600"
                          fill={inkColor}
                        >
                          {span.content}
                        </text>
                      )}
                    </>
                  )}

                  {/* Clickable forensic bounding box */}
                  <rect
                    x={x}
                    y={y}
                    width={w}
                    height={h}
                    fill={statusFillColor(span.auditStatus, isSelected)}
                    stroke={stroke}
                    strokeWidth={isSelected ? 2.2 : 1.15}
                    strokeDasharray={isObliterated ? '5 3' : undefined}
                    className="cursor-pointer transition-opacity"
                    onClick={() => onSelectSpan(span.id)}
                  />

                  {/* Compact calibrated span index marker with paper halo for legibility over stamps */}
                  <text
                    x={x + w - 4}
                    y={y - 4}
                    textAnchor="end"
                    fontFamily="IBM Plex Mono, monospace"
                    fontSize="9.5"
                    fontWeight="600"
                    fill={stroke}
                    stroke={paperFill}
                    strokeWidth="3"
                    paintOrder="stroke"
                  >
                    {span.id} · r={span.renderResidualScore.toFixed(3)}
                  </text>
                </g>
              );
            })}

            {/* Calibrated crosshair lines on pointer hover */}
            {cursorNorm && (
              <g aria-hidden="true" pointerEvents="none">
                <line
                  x1={cursorNorm.x * VIEWBOX_W}
                  y1={0}
                  x2={cursorNorm.x * VIEWBOX_W}
                  y2={VIEWBOX_H}
                  stroke="#1d4ed8"
                  strokeWidth="0.75"
                  strokeDasharray="3 3"
                  opacity="0.55"
                />
                <line
                  x1={0}
                  y1={cursorNorm.y * VIEWBOX_H}
                  x2={VIEWBOX_W}
                  y2={cursorNorm.y * VIEWBOX_H}
                  stroke="#1d4ed8"
                  strokeWidth="0.75"
                  strokeDasharray="3 3"
                  opacity="0.55"
                />
              </g>
            )}
          </svg>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 bg-slate-50 px-4 py-2 text-xs text-slate-600">
        <span>{activeLayerMeta.description}</span>
        <div className="flex items-center gap-4 font-mono text-[11px]">
          <span className="inline-flex items-center gap-1.5 text-blue-700">
            <span className="h-2.5 w-2.5 border border-blue-700 bg-blue-700/15" aria-hidden="true" />
            Verified
          </span>
          <span className="inline-flex items-center gap-1.5 text-amber-700">
            <span className="h-2.5 w-2.5 border border-amber-700 bg-amber-700/15" aria-hidden="true" />
            Corrected
          </span>
          <span className="inline-flex items-center gap-1.5 text-rose-700">
            <span className="h-2.5 w-2.5 border border-dashed border-rose-700 bg-rose-700/15" aria-hidden="true" />
            NeedsHumanReview
          </span>
        </div>
      </div>
    </section>
  );
}
