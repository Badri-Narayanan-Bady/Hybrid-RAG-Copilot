import { validateAnswerCitations } from './citationValidator.ts';
import type {
  EvidenceSource,
  FaithfulnessClaimEvaluation,
  SemanticFaithfulnessResult,
} from './types.ts';

export interface RawJudgeClaim {
  claimText: string;
  citedIds?: string[];
  supportingEvidenceIds?: string[];
  verdict: 'supported' | 'partially_supported' | 'unsupported' | 'contradicted';
  rationale: string;
}

export interface RawJudgeOutput {
  claims?: RawJudgeClaim[];
  answerCompleteness?: number;
  missingFacts?: string[];
  rationale?: string;
}

export function buildUnavailableFaithfulnessResult(
  reason = 'Semantic faithfulness evaluation unavailable.'
): SemanticFaithfulnessResult {
  return {
    available: false,
    score: null,
    claimSupportPrecision: null,
    unsupportedClaimRate: null,
    citationPrecision: null,
    citationCoverage: null,
    answerCompleteness: null,
    abstentionCorrectness: null,
    claims: [],
    unsupportedClaims: [],
    contradictions: [],
    missingFacts: [],
    judgeProvider: null,
    judgeModel: null,
    sameFamilyBiasWarning: null,
    unavailableReason: reason,
  };
}

/**
 * Computes reproducible, deterministic claim-level faithfulness metrics from
 * the LLM judge's atomic claim decomposition & verification payload, cleanly
 * separated from deterministic syntactic citation validation.
 */
export function computeFaithfulnessMetricsFromJudge(params: {
  answer: string;
  sources: EvidenceSource[];
  rawJudge: RawJudgeOutput;
  judgeProvider: string;
  judgeModel: string;
  generationProviderLabel?: string;
  expectedAbstention?: boolean | null;
}): SemanticFaithfulnessResult {
  const validSourceIds = new Set(params.sources.map((s) => s.citationId.toUpperCase()));
  const citationVal = validateAnswerCitations(params.answer, params.sources);

  const rawClaims = Array.isArray(params.rawJudge.claims) ? params.rawJudge.claims : [];
  const normalizedClaims: FaithfulnessClaimEvaluation[] = rawClaims
    .filter((c) => typeof c?.claimText === 'string' && c.claimText.trim().length > 0)
    .map((c, idx) => {
      const citedIds = Array.isArray(c.citedIds)
        ? c.citedIds.map((id) => String(id).trim().toUpperCase()).filter(Boolean)
        : [];
      const supportingEvidenceIds = Array.isArray(c.supportingEvidenceIds)
        ? c.supportingEvidenceIds
            .map((id) => String(id).trim().toUpperCase())
            .filter((id) => validSourceIds.has(id))
        : [];

      let verdict = c.verdict;
      if (
        verdict !== 'supported' &&
        verdict !== 'partially_supported' &&
        verdict !== 'unsupported' &&
        verdict !== 'contradicted'
      ) {
        verdict = supportingEvidenceIds.length > 0 ? 'supported' : 'unsupported';
      }

      return {
        claimId: `C${idx + 1}`,
        claimText: c.claimText.trim(),
        citedIds,
        supportingEvidenceIds,
        verdict,
        rationale: String(c.rationale || '').trim(),
      };
    });

  // If the answer explicitly abstained and expectedAbstention is true (or sources empty)
  if (citationVal.abstained && normalizedClaims.length === 0) {
    const abstentionCorrectness =
      typeof params.expectedAbstention === 'boolean' ? params.expectedAbstention : null;
    return {
      available: true,
      score: abstentionCorrectness === false ? 0 : 1,
      claimSupportPrecision: 1,
      unsupportedClaimRate: 0,
      citationPrecision: 1,
      citationCoverage: 1,
      answerCompleteness: abstentionCorrectness === false ? 0 : 1,
      abstentionCorrectness,
      claims: [],
      unsupportedClaims: [],
      contradictions: [],
      missingFacts: Array.isArray(params.rawJudge.missingFacts)
        ? params.rawJudge.missingFacts.map(String)
        : [],
      judgeProvider: params.judgeProvider,
      judgeModel: params.judgeModel,
      sameFamilyBiasWarning: buildSameFamilyWarning(
        params.judgeProvider,
        params.judgeModel,
        params.generationProviderLabel
      ),
      rationale: params.rawJudge.rationale || 'Answer abstained due to insufficient supporting evidence.',
    };
  }

  let supportPoints = 0;
  let unsupportedCount = 0;
  const unsupportedClaims: string[] = [];
  const contradictions: string[] = [];

  let totalCitedReferences = 0;
  let accurateCitedReferences = 0;

  for (const claim of normalizedClaims) {
    if (claim.verdict === 'supported') {
      supportPoints += 1;
    } else if (claim.verdict === 'partially_supported') {
      supportPoints += 0.5;
    } else if (claim.verdict === 'contradicted') {
      unsupportedCount += 1;
      contradictions.push(claim.claimText);
    } else {
      unsupportedCount += 1;
      unsupportedClaims.push(claim.claimText);
    }

    const supportSet = new Set(claim.supportingEvidenceIds);
    for (const citedId of claim.citedIds) {
      totalCitedReferences += 1;
      if (
        validSourceIds.has(citedId) &&
        supportSet.has(citedId) &&
        (claim.verdict === 'supported' || claim.verdict === 'partially_supported')
      ) {
        accurateCitedReferences += 1;
      }
    }
  }

  const totalClaims = normalizedClaims.length;
  const claimSupportPrecision =
    totalClaims > 0 ? Number((supportPoints / totalClaims).toFixed(3)) : 0;
  const unsupportedClaimRate =
    totalClaims > 0 ? Number((unsupportedCount / totalClaims).toFixed(3)) : 0;
  const citationPrecision =
    totalCitedReferences > 0
      ? Number((accurateCitedReferences / totalCitedReferences).toFixed(3))
      : citationVal.validCitedIds.length > 0 && unsupportedCount === 0
        ? 1
        : 0;

  const completenessRaw =
    typeof params.rawJudge.answerCompleteness === 'number'
      ? Math.max(0, Math.min(1, params.rawJudge.answerCompleteness))
      : totalClaims > 0
        ? claimSupportPrecision
        : 0;
  const answerCompleteness = Number(completenessRaw.toFixed(3));

  const abstentionCorrectness =
    typeof params.expectedAbstention === 'boolean'
      ? citationVal.abstained === params.expectedAbstention
      : null;

  // Composite score combines claim support precision (60%), citation precision (25%), completeness (15%),
  // with an explicit penalty if contradictions exist
  const rawScore =
    0.6 * claimSupportPrecision +
    0.25 * citationPrecision +
    0.15 * answerCompleteness -
    (contradictions.length > 0 ? 0.25 : 0);
  const score = Number(Math.max(0, Math.min(1, rawScore)).toFixed(3));

  return {
    available: true,
    score,
    claimSupportPrecision,
    unsupportedClaimRate,
    citationPrecision,
    citationCoverage: citationVal.citationCoverage,
    answerCompleteness,
    abstentionCorrectness,
    claims: normalizedClaims,
    unsupportedClaims,
    contradictions,
    missingFacts: Array.isArray(params.rawJudge.missingFacts)
      ? params.rawJudge.missingFacts.map(String)
      : [],
    judgeProvider: params.judgeProvider,
    judgeModel: params.judgeModel,
    sameFamilyBiasWarning: buildSameFamilyWarning(
      params.judgeProvider,
      params.judgeModel,
      params.generationProviderLabel
    ),
    rationale: params.rawJudge.rationale,
  };
}

function buildSameFamilyWarning(
  judgeProvider: string,
  judgeModel: string,
  generationProviderLabel?: string
): string | null {
  if (!generationProviderLabel) return null;
  const genLower = generationProviderLabel.toLowerCase();
  const judgeLower = `${judgeProvider}:${judgeModel}`.toLowerCase();
  if (
    genLower === judgeLower ||
    (genLower.includes('gemini') && judgeLower.includes('gemini')) ||
    (genLower.includes(judgeModel.toLowerCase()) && judgeModel.length > 0)
  ) {
    return `Same-family judge disclosure: ${judgeModel} evaluated output from ${generationProviderLabel}. Configure JUDGE_PROVIDER / JUDGE_MODEL for cross-model auditing.`;
  }
  return null;
}
