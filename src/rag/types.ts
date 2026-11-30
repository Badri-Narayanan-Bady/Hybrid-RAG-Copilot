export type DocumentType = 'pdf' | 'md';

export type DocumentStatus = 'indexed' | 'warning' | 'failed';

export type RetrievalMode = 'dense' | 'bm25' | 'hybrid' | 'hybrid_reranked';

export type RerankerMode =
  | 'neural_cross_encoder'
  | 'llm_joint_scorer'
  | 'deterministic_heuristic'
  | 'none';

export interface RerankerDescriptor {
  engine: string;
  mode: RerankerMode;
  isGenuineCrossEncoder: boolean;
  disclosure: string;
}

export interface DocumentRecord {
  documentId: string;
  documentName: string;
  documentType: DocumentType;
  fileSizeBytes: number;
  pageCount: number | null;
  chunkCount: number;
  sourceHash: string;
  uploadedAt: string;
  status: DocumentStatus;
  isSample: boolean;
  warnings: string[];
  errorMessage?: string;
}

export interface ParsedBlock {
  section: string;
  pageStart: number | null;
  pageEnd: number | null;
  text: string;
  blockType: 'paragraph' | 'heading' | 'list' | 'table' | 'code';
}

export interface ParsedDocumentResult {
  documentName: string;
  documentType: DocumentType;
  pageCount: number | null;
  blocks: ParsedBlock[];
  warnings: string[];
  rawCharCount: number;
}

export interface ChunkMetadata {
  documentId: string;
  documentName: string;
  documentType: DocumentType;
  chunkId: string;
  section: string;
  pageStart: number | null;
  pageEnd: number | null;
  chunkIndex: number;
  content: string;
  sourceHash: string;
  tokenEstimate: number;
  isSample: boolean;
}

export interface RetrievalCandidate {
  chunk: ChunkMetadata;
  denseRank: number | null;
  denseScore: number | null;
  bm25Rank: number | null;
  bm25Score: number | null;
  matchedTerms?: string[];
  rrfScore: number;
  rerankerScore: number | null;
  finalRank: number;
}

export interface EvidenceSource {
  citationId: string; // S1, S2, ...
  chunkId: string;
  documentId: string;
  documentName: string;
  documentType: DocumentType;
  section: string;
  pageStart: number | null;
  pageEnd: number | null;
  content: string;
  denseRank: number | null;
  denseScore: number | null;
  bm25Rank: number | null;
  bm25Score: number | null;
  matchedTerms?: string[];
  rrfScore: number;
  rerankerScore: number | null;
  isSample: boolean;
}

export interface CitationValidationResult {
  isValid: boolean;
  citedIds: string[];
  validCitedIds: string[];
  unknownCitedIds: string[];
  uncitedSubstantiveSentences: string[];
  unsupportedNumbers: string[];
  citationCoverage: number;
  abstained: boolean;
  warnings: string[];
}

export type ProviderHealthState =
  | 'available'
  | 'degraded'
  | 'unavailable'
  | 'not_configured'
  | 'rate_limited'
  | 'auth_failure';

export type FaithfulnessClaimVerdict =
  | 'supported'
  | 'partially_supported'
  | 'unsupported'
  | 'contradicted';

export interface FaithfulnessClaimEvaluation {
  claimId: string;
  claimText: string;
  citedIds: string[];
  supportingEvidenceIds: string[];
  verdict: FaithfulnessClaimVerdict;
  rationale: string;
}

export interface SemanticFaithfulnessResult {
  available: boolean;
  score: number | null;
  claimSupportPrecision: number | null;
  unsupportedClaimRate: number | null;
  citationPrecision: number | null;
  citationCoverage: number | null;
  answerCompleteness: number | null;
  abstentionCorrectness: boolean | null;
  claims: FaithfulnessClaimEvaluation[];
  unsupportedClaims: string[];
  contradictions: string[];
  missingFacts: string[];
  judgeProvider: string | null;
  judgeModel: string | null;
  sameFamilyBiasWarning: string | null;
  rationale?: string;
  unavailableReason?: string;
}

export interface AskResponse {
  answer: string;
  abstained: boolean;
  generationAvailable: boolean;
  generationProvider: string;
  generationError?: string;
  preservedEvidenceMessage?: string;
  retrievalMode: RetrievalMode;
  embeddingEngine: string;
  rerankerEngine: string;
  rerankerInfo?: RerankerDescriptor;
  sources: EvidenceSource[];
  validation: CitationValidationResult;
  faithfulness?: SemanticFaithfulnessResult;
  timings: {
    retrievalMs: number;
    rerankingMs: number;
    generationMs: number;
    totalMs: number;
  };
  suggestedFollowUpTerms?: string[];
}

export interface ConversationTurn {
  id: string;
  question: string;
  createdAt: string;
  response: AskResponse;
}

export interface InspectionResponse {
  query: string;
  embeddingEngine: string;
  rerankerEngine: string;
  rerankerInfo: RerankerDescriptor;
  denseResults: RetrievalCandidate[];
  bm25Results: RetrievalCandidate[];
  hybridRrfResults: RetrievalCandidate[];
  rerankedResults: RetrievalCandidate[];
  timings: {
    denseMs: number;
    bm25Ms: number;
    rrfMs: number;
    rerankMs: number;
  };
}

export interface AppSettings {
  chunkSizeTokens: number;
  chunkOverlapTokens: number;
  minChunkTokens: number;
  maxChunkTokens: number;
  topKCandidates: number;
  rrfK: number;
  finalContextSize: number;
  defaultRetrievalMode: RetrievalMode;
  enableReranker: boolean;
}

export interface VectorIndexMetadata {
  indexVersion: string;
  embeddingProvider: string;
  modelIdentifier: string;
  modelRevision: string;
  embeddingDimension: number;
  normalization: 'L2';
  createdAt: string;
  chunkCount: number;
  chunkConfig: {
    chunkSizeTokens: number;
    chunkOverlapTokens: number;
    minChunkTokens: number;
    maxChunkTokens: number;
  };
}

export interface ProviderDiagnosticInfo {
  id: string;
  label: string;
  configured: boolean;
  status: ProviderHealthState;
  model: string;
  endpointConfigured: boolean;
  credentialConfigured: boolean;
  streamingSupported: boolean;
  lastSuccessAt: string | null;
  lastFailureAt: string | null;
  lastErrorCategory: string | null;
  notes: string;
}

export type WorkspaceLifecycleState =
  | 'INITIALIZING'
  | 'READY'
  | 'RECOVERING'
  | 'DEGRADED'
  | 'FAILED';

export interface StorageHealthDiagnostics {
  adapter: string;
  writable: boolean;
  durableWarning: string | null;
}

export interface ProviderStatus {
  activeEmbeddingEngine: string;
  activeEmbeddingProvider: string;
  activeRerankerEngine: string;
  rerankerInfo: RerankerDescriptor;
  activeLlmProvider: string;
  activeLlmModel: string;
  generationStatus: ProviderHealthState;
  generationAvailable: boolean;
  faithfulnessJudgeAvailable: boolean;
  faithfulnessJudgeModel: string | null;
  sameFamilyJudgeBias: boolean;
  ocrPolicy: string;
  providerReason: string;
  supportedProviders: ProviderDiagnosticInfo[];
  workspaceLifecycle?: {
    state: WorkspaceLifecycleState;
    message?: string;
    recoveredArtifacts?: string[];
  };
  storageHealth?: StorageHealthDiagnostics;
  indexHealth: {
    indexVersion: string;
    compatible: boolean;
    documentCount: number;
    chunkCount: number;
    embeddingDimension: number;
    embeddingEngineOnDisk: string | null;
    availableVectorIndexes: VectorIndexMetadata[];
    needsRebuild: boolean;
    rebuildReason?: string;
  };
}

export type BenchmarkConfigId = 'A_DENSE' | 'B_BM25' | 'C_HYBRID_RRF' | 'D_HYBRID_RERANK';

export interface EvaluationQuestion {
  id: string;
  question: string;
  category:
    | 'direct'
    | 'multi_section'
    | 'technical_identifier'
    | 'numerical_table'
    | 'semantic'
    | 'insufficient_evidence'
    | 'conflicting_passages';
  referenceAnswer: string;
  expectedAbstention: boolean;
  groundTruthAnchors: Array<{
    documentName: string;
    anchorSubstring: string;
    sectionHint?: string;
  }>;
}

export interface QuestionEvalResult {
  questionId: string;
  question: string;
  category: EvaluationQuestion['category'];
  expectedAbstention: boolean;
  relevantChunkIds: string[];
  retrievedChunkIds: string[];
  recallAt3: number;
  recallAt5: number;
  recallAt10: number;
  hitRateAt3: number;
  hitRateAt5: number;
  hitRateAt10: number;
  mrr: number;
  ndcgAt5: number;
  ndcgAt10: number;
  latencyMs: number;
  citationValidity?: number | null;
  citationCoverage?: number | null;
  faithfulnessScore?: number | null;
  faithfulnessRationale?: string;
  abstentionCorrect?: boolean | null;
  answerPreview?: string;
}

export interface BenchmarkConfigSummary {
  configId: BenchmarkConfigId;
  label: string;
  retrievalMethod: string;
  rerankingMethod: string;
  rerankerMode: RerankerMode;
  questionCount: number;
  answerableQuestionCount: number;
  recallAt3: number;
  recallAt5: number;
  recallAt10: number;
  hitRateAt3: number;
  hitRateAt5: number;
  hitRateAt10: number;
  mrr: number;
  ndcgAt5: number;
  ndcgAt10: number;
  avgRetrievalLatencyMs: number;
  avgRerankingLatencyMs: number;
  avgGenerationLatencyMs: number | null;
  citationValidityRate: number | null;
  citationCoverageRate: number | null;
  unsupportedClaimRate: number | null;
  abstentionAccuracy: number | null;
  faithfulnessEstimate: number | null;
  faithfulnessNote: string;
}

export interface BenchmarkReport {
  reportId: string;
  executedAt: string;
  datasetVersion: string;
  embeddingEngine: string;
  rerankerEngine: string;
  rerankerInfo: RerankerDescriptor;
  judgeModel: string | null;
  faithfulnessEvaluated: boolean;
  configuration: {
    topKCandidates: number;
    rrfK: number;
    finalContextSize: number;
    chunkSizeTokens: number;
    chunkOverlapTokens: number;
  };
  summaries: BenchmarkConfigSummary[];
  perQuestionByConfig: Record<BenchmarkConfigId, QuestionEvalResult[]>;
}

export interface ActivityEvent {
  id: string;
  type: 'upload' | 'reindex' | 'delete' | 'ask' | 'benchmark' | 'error';
  title: string;
  detail: string;
  timestamp: string;
  status: 'success' | 'warning' | 'error' | 'info';
}

export interface OnboardingProgress {
  hasUploadedOrLoadedDocs: boolean;
  hasIndexedDocs: boolean;
  hasAskedQuestion: boolean;
  hasInspectedCitation: boolean;
  hasInspectedRetrieval: boolean;
  hasRunBenchmark: boolean;
}
