import { Download, Check } from 'lucide-react';
import type { WorkbenchView } from '../types/forensic';

interface TopBarProps {
  activeView: WorkbenchView;
  onSelectView: (view: WorkbenchView) => void;
  onExportJson: () => void;
  exportConfirmed: boolean;
}

const NAV_ITEMS: { id: WorkbenchView; label: string }[] = [
  { id: 'workbench', label: 'Audit Workbench' },
  { id: 'ablation', label: 'Ablation Matrix' },
  { id: 'architecture', label: 'Architecture' },
];

export function TopBar({
  activeView,
  onSelectView,
  onExportJson,
  exportConfirmed,
}: TopBarProps) {
  return (
    <header className="sticky top-0 z-30 h-14 border-b border-slate-200 bg-white/95 backdrop-blur-sm">
      <div className="mx-auto flex h-full max-w-[1440px] items-center justify-between px-5">
        <div className="flex items-center gap-2.5 shrink-0">
          <svg
            aria-hidden="true"
            viewBox="0 0 24 24"
            className="h-5 w-5 text-blue-700"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.75"
          >
            <rect x="3" y="3" width="18" height="18" rx="1.5" />
            <path d="M7 8h10M7 12h6M7 16h8" />
            <circle cx="16.5" cy="14.5" r="2.25" />
          </svg>
          <span className="font-mono text-sm font-semibold tracking-tight text-slate-900 whitespace-nowrap">
            forensic-pdf
          </span>
        </div>

        <nav aria-label="Primary sections" className="flex items-center gap-1">
          {NAV_ITEMS.map((item) => {
            const isActive = activeView === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={isActive ? 'page' : undefined}
                onClick={() => onSelectView(item.id)}
                className={`relative px-3.5 py-2 text-sm font-medium whitespace-nowrap transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 ${
                  isActive
                    ? 'text-blue-700'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {item.label}
                {isActive && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-3 -bottom-[9px] h-[2px] bg-blue-700"
                  />
                )}
              </button>
            );
          })}
        </nav>

        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={onExportJson}
            className="inline-flex items-center gap-2 rounded border border-blue-700 bg-blue-700 px-3.5 py-1.5 text-xs font-medium text-white whitespace-nowrap transition-colors hover:bg-blue-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700"
          >
            {exportConfirmed ? (
              <>
                <Check className="h-3.5 w-3.5" aria-hidden="true" />
                <span>JSON Exported</span>
              </>
            ) : (
              <>
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Export Audit JSON</span>
              </>
            )}
          </button>
        </div>
      </div>
    </header>
  );
}
