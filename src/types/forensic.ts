export type PdfSpecies =
  | 'MrcLayered'
  | 'Jbig2SharedDict'
  | 'PoisonedLogic'
  | 'SevereRasterScan';

export type AuditStatus = 'Verified' | 'Corrected' | 'NeedsHumanReview';

export type ExtractionPath =
  | 'MrcMaskTribunal'
  | 'HighDpiVectorTribunal'
  | 'MultiViewTribunal'
  | 'LuckyImagingTribunal'
  | 'TableSkeletonTribunal'
  | 'ReverseRenderVerified'
  | 'ObliterationAbstained';

export type SpanKind = 'Text' | 'LatexMath' | 'TableCell' | 'Unreadable';

export type PhysicalLayerMode =
  | 'Raw'
  | 'DeStamp'
  | 'IllumNorm'
  | 'ResidualHeatmap';

export type AuditFilterStatus = 'All' | AuditStatus;

export type WorkbenchView = 'workbench' | 'ablation' | 'architecture';

export type ExportPreviewTab = 'inspector' | 'markdown' | 'json';

export interface BBoxNorm {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface ForensicSpanRecord {
  id: string;
  pageIndex: number;
  bboxNorm: BBoxNorm;
  kind: SpanKind;
  content: string;
  groundTruth: string;
  extractionPath: ExtractionPath;
  modelAText: string;
  modelBText: string;
  consensusEntropy: number;
  visualGroundingDelta: number;
  renderResidualScore: number;
  obliterationRatio: number;
  retryRounds: number;
  auditStatus: AuditStatus;
  notes: string;
  tableCell?: {
    row: number;
    col: number;
    rowspan: number;
    colspan: number;
  };
  stitchedFromPrevPage?: boolean;
}

export interface CaseDiagnosticMetric {
  label: string;
  value: string;
  detail: string;
}

export interface BenchmarkCaseRecord {
  id: string;
  caseNumber: string;
  shortTitle: string;
  title: string;
  species: PdfSpecies;
  speciesCorrect: boolean;
  pageCount: number;
  runtimeSeconds: number;
  baselineACer: number;
  baselineBCer: number;
  tribunalCer: number;
  fullEngineCer: number;
  fullEngineWer: number;
  textEditSimilarity: number;
  tedsScore: number | null;
  tedsStructureScore: number | null;
  formulaCdmScore: number | null;
  readingOrderSimilarity: number;
  recoveredSkewDeg?: number;
  recoveredCurlPx?: number;
  chromaticStainEnergy?: number;
  hallucinationRecall: number | null;
  degradationSummary: string;
  pipelinePathSummary: string;
  diagnostics: CaseDiagnosticMetric[];
  spans: ForensicSpanRecord[];
}

export interface AdversarialResidualProbe {
  label: string;
  hypothesis: string;
  residualScore: number;
  forwardChamferPx: number;
  backwardChamferPx: number;
  verdict: 'Accepted' | 'Rejected (Omission)' | 'Rejected (Hallucination)';
}

export interface CrateArchitectureItem {
  name: string;
  layer: string;
  role: string;
  keyCrates: string[];
  verifiedGate: string;
}

export interface OmniDocV16Summary {
  overallScore: number;
  textEditSimilarity: number;
  tableTeds: number;
  tableTedsStructure: number;
  formulaCdm: number;
  readingOrderSimilarity: number;
  totalRuntimeSeconds: number;
}

export interface BenchmarkSuiteData {
  engineVersion: string;
  runtimeSpec: string;
  hardwareTarget: string;
  modelASpec: string;
  modelBSpec: string;
  speciesAccuracyPct: number;
  speciesCorrectCount: number;
  speciesTotalCount: number;
  meanBaselineACer: number;
  meanBaselineBCer: number;
  meanTribunalCer: number;
  meanFullEngineCer: number;
  meanFullEngineWer: number;
  tableTedsScore: number;
  hallucinationRecall: number;
  omnidocV16: OmniDocV16Summary;
  cases: BenchmarkCaseRecord[];
  adversarialProbes: AdversarialResidualProbe[];
  crates: CrateArchitectureItem[];
}
