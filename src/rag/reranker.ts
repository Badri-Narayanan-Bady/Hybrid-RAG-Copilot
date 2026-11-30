import { tokenizeTechnicalText } from './tokenizer.ts';
import type { RetrievalCandidate } from './types.ts';

/**
 * Deterministic CPU Cross-Feature Passage Scorer.
 * Evaluates query-passage alignment across:
 * 1. Exact query token coverage & rare/technical identifier match ratio
 * 2. Adjacent bigram / phrase proximity density inside the passage
 * 3. Section heading alignment with query terms
 * 4. Numerical / version / code literal match bonus
 * 5. Prior RRF rank fusion signal
 *
 * Used directly for fast deterministic scoring and as fallback when no
 * remote Cross-Encoder / LLM scorer is active.
 */
export function computeDeterministicCrossScore(
  query: string,
  candidate: RetrievalCandidate
): number {
  const qTokens = tokenizeTechnicalText(query);
  if (qTokens.length === 0) return candidate.rrfScore;

  const uniqueQ = Array.from(new Set(qTokens));
  const passageLower = candidate.chunk.content.toLowerCase();
  const sectionLower = candidate.chunk.section.toLowerCase();
  const passageTokens = tokenizeTechnicalText(candidate.chunk.content);
  const sectionTokens = new Set(tokenizeTechnicalText(candidate.chunk.section));
  const passageTokenSet = new Set(passageTokens);

  // 1. Token coverage + exact technical token boost
  let matchedWeight = 0;
  let totalWeight = 0;
  let sectionHits = 0;

  for (const qt of uniqueQ) {
    const isTechnical = /[0-9+\-_./:#]/.test(qt) || qt.length >= 7;
    const weight = isTechnical ? 2.0 : 1.0;
    totalWeight += weight;

    if (passageTokenSet.has(qt) || passageLower.includes(qt)) {
      matchedWeight += weight;
    }
    if (sectionTokens.has(qt) || sectionLower.includes(qt)) {
      sectionHits += 1;
    }
  }

  const coverageScore = totalWeight > 0 ? matchedWeight / totalWeight : 0;
  const sectionAlignment = uniqueQ.length > 0 ? sectionHits / uniqueQ.length : 0;

  // 2. Adjacent query bigram phrase proximity
  let bigramHits = 0;
  let bigramTotal = Math.max(0, qTokens.length - 1);
  for (let i = 0; i < qTokens.length - 1; i++) {
    const phrase = `${qTokens[i]} ${qTokens[i + 1]}`;
    if (passageLower.includes(phrase)) {
      bigramHits += 1;
    }
  }
  const phraseScore = bigramTotal > 0 ? bigramHits / bigramTotal : 0;

  // 3. Minimum span density: how tightly query tokens cluster in the passage
  const positions: number[] = [];
  for (let i = 0; i < passageTokens.length; i++) {
    if (uniqueQ.includes(passageTokens[i])) {
      positions.push(i);
    }
  }
  let proximityScore = 0;
  if (positions.length >= 2) {
    const span = positions[positions.length - 1] - positions[0] + 1;
    proximityScore = Math.min(1, uniqueQ.length / Math.max(uniqueQ.length, span * 0.35));
  } else if (positions.length === 1) {
    proximityScore = 0.25;
  }

  // 4. Normalize RRF contribution into [0, 1] scale
  const rrfNormalized = Math.min(1, candidate.rrfScore / 0.035);

  const combined =
    0.45 * coverageScore +
    0.20 * phraseScore +
    0.15 * sectionAlignment +
    0.10 * proximityScore +
    0.10 * rrfNormalized;

  return Number(Math.max(0, Math.min(1, combined)).toFixed(6));
}

export function applyDeterministicReranking(
  query: string,
  candidates: RetrievalCandidate[],
  topN = 6
): RetrievalCandidate[] {
  const scored = candidates.map((c) => ({
    ...c,
    rerankerScore: computeDeterministicCrossScore(query, c),
  }));

  scored.sort((a, b) => {
    const sa = a.rerankerScore ?? 0;
    const sb = b.rerankerScore ?? 0;
    if (sb !== sa) return sb - sa;
    if (b.rrfScore !== a.rrfScore) return b.rrfScore - a.rrfScore;
    return a.chunk.chunkId.localeCompare(b.chunk.chunkId);
  });

  return scored.slice(0, topN).map((c, idx) => ({
    ...c,
    finalRank: idx + 1,
  }));
}
