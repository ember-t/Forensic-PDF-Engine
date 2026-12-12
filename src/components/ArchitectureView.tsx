import { useState } from 'react';
import { Check, Copy } from 'lucide-react';
import type { BenchmarkSuiteData } from '../types/forensic';

interface ArchitectureViewProps {
  suite: BenchmarkSuiteData;
}

const CLI_COMMANDS = [
  {
    id: 'setup',
    label: 'Install the offline models for OCR and the experimental pipeline',
    command: 'cargo run --release -p forensic-pdf-cli -- setup --legacy',
  },
  {
    id: 'synth',
    label: 'Generate 10 Adversarial Synthetic PDFs',
    command: 'cargo run --release -p forensic-pdf-cli -- synth --output-dir ./samples-v16',
  },
  {
    id: 'ocr',
    label: 'Stream OCR results and write review reports',
    command: 'cargo run --release -p forensic-pdf-cli -- ocr ./samples-v16/case_05_multipage_lucky_book.pdf --stream-lines',
  },
  {
    id: 'analyze',
    label: 'Analyze Unseen Violet/Teal Watermark + -6.2° Skew PDF',
    command:
      'cargo run --release -p forensic-pdf-cli -- analyze ./samples-v16/case_10_violet_watermark_skew.pdf --output-dir ./audit_out',
  },
  {
    id: 'benchmark',
    label: 'Run Full 10-Case Synthetic Ablation Suite (98.43%)',
    command:
      'cargo run --release -p forensic-pdf-cli -- benchmark --testbed-dir ./samples-v16 --output-dir ./bench_v16 --force',
  },
];

export function ArchitectureView({ suite }: ArchitectureViewProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const handleCopy = async (id: string, cmd: string) => {
    try {
      await navigator.clipboard.writeText(cmd);
    } catch {
      // Clipboard API may be unavailable in non-secure headless contexts.
    }
    setCopiedId(id);
    window.setTimeout(() => {
      setCopiedId((current) => (current === id ? null : current));
    }, 1800);
  };

  return (
    <div className="space-y-6">
      {/* Runtime & Heterogeneous Model Specification */}
      <section className="border border-slate-200 bg-white">
        <div className="border-b border-slate-200 bg-slate-50 px-5 py-3">
          <h2 className="text-sm font-semibold text-slate-900">
            Pure-Rust Single-Process Runtime &amp; Heterogeneous Neural Stack
          </h2>
        </div>
        <div className="grid grid-cols-1 divide-y divide-slate-200 md:grid-cols-3 md:divide-x md:divide-y-0">
          <div className="p-4">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Hard Invariants
            </div>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-800">
              {suite.runtimeSpec}. All PDF container inspection, FFT phase alignment, neural inference, and reverse vector rendering execute inside one native Rust binary.
            </p>
          </div>
          <div className="p-4">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Model A (Candle Native)
            </div>
            <p className="mt-1.5 font-mono text-xs leading-relaxed text-slate-800">
              {suite.modelASpec}
            </p>
          </div>
          <div className="p-4">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Model B (ONNX Runtime)
            </div>
            <p className="mt-1.5 font-mono text-xs leading-relaxed text-slate-800">
              {suite.modelBSpec}
            </p>
          </div>
        </div>
      </section>

      {/* 8-Crate Cargo Workspace Map */}
      <section className="border border-slate-200 bg-white">
        <div className="border-b border-slate-200 bg-slate-50 px-5 py-3">
          <h2 className="text-sm font-semibold text-slate-900">
            8-Crate Layered Cargo Workspace
          </h2>
        </div>

        <div className="divide-y divide-slate-200">
          {suite.crates.map((crate) => (
            <div
              key={crate.name}
              className="grid grid-cols-1 gap-3 px-5 py-4 lg:grid-cols-12 lg:items-start"
            >
              <div className="lg:col-span-3">
                <div className="font-mono text-xs font-semibold text-blue-700">
                  {crate.name}
                </div>
                <div className="mt-0.5 text-xs text-slate-500">{crate.layer}</div>
              </div>
              <div className="lg:col-span-6">
                <p className="text-xs leading-relaxed text-slate-800">{crate.role}</p>
                <div className="mt-1.5 font-mono text-[11px] text-slate-500">
                  Dependencies: {crate.keyCrates.join(' · ')}
                </div>
              </div>
              <div className="lg:col-span-3 lg:text-right">
                <div className="font-mono text-[11px] font-medium text-emerald-700">
                  {crate.verifiedGate}
                </div>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Reproducible CLI commands */}
      <section className="border border-slate-200 bg-white">
        <div className="border-b border-slate-200 bg-slate-50 px-5 py-3">
          <h2 className="text-sm font-semibold text-slate-900">
            Reproducible Pure-Rust CLI Commands
          </h2>
        </div>
        <div className="divide-y divide-slate-200">
          {CLI_COMMANDS.map((item) => {
            const isCopied = copiedId === item.id;
            return (
              <div
                key={item.id}
                className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5"
              >
                <div className="min-w-0 flex-1">
                  <div className="text-xs font-medium text-slate-700">{item.label}</div>
                  <pre className="mt-1 overflow-x-auto font-mono text-xs text-slate-900">
                    <code>{item.command}</code>
                  </pre>
                </div>
                <button
                  type="button"
                  onClick={() => handleCopy(item.id, item.command)}
                  aria-label={`Copy command: ${item.label}`}
                  className="inline-flex items-center gap-1.5 rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-blue-700"
                >
                  {isCopied ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-700" aria-hidden="true" />
                      <span>Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Copy</span>
                    </>
                  )}
                </button>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
