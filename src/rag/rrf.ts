import type { BM25SearchHit } from './bm25.ts';
import type { ChunkMetadata, RetrievalCandidate } from './types.ts';
import type { VectorSearchHit } from './vectorStore.ts';

/**
 * Reciprocal Rank Fusion (RRF):
 *   RRF(d) = sum_{r in R} 1 / (k + rank_r(d))
 *
 * Combines dense vector and sparse BM25 rankings deterministically by chunkId,
 * deduplicates overlapping hits, and preserves original ranks and raw scores
 * for retrieval inspection.
 */
export function reciprocalRankFusion(params: {
  denseHits: VectorSearchHit[];
  bm25Hits: BM25SearchHit[];
  chunkMap: Map<string, ChunkMetadata>;
  k?: number;
  topK?: number;
}): RetrievalCandidate[] {
  const k = Math.max(1, params.k ?? 60);
  const topK = Math.max(1, params.topK ?? 20);

  const merged = new Map<
    string,
    {
      chunk: ChunkMetadata;
      denseRank: number | null;
      denseScore: number | null;
      bm25Rank: number | null;
      bm25Score: number | null;
      matchedTerms?: string[];
      rrfScore: number;
    }
  >();

  for (const hit of params.denseHits) {
    const chunk = params.chunkMap.get(hit.chunkId);
    if (!chunk) continue;
    const contribution = 1 / (k + hit.rank);
    const existing = merged.get(hit.chunkId);
    if (existing) {
      existing.denseRank = hit.rank;
      existing.denseScore = hit.score;
      existing.rrfScore += contribution;
    } else {
      merged.set(hit.chunkId, {
        chunk,
        denseRank: hit.rank,
        denseScore: hit.score,
        bm25Rank: null,
        bm25Score: null,
        rrfScore: contribution,
      });
    }
  }

  for (const hit of params.bm25Hits) {
    const chunk = params.chunkMap.get(hit.chunkId);
    if (!chunk) continue;
    const contribution = 1 / (k + hit.rank);
    const existing = merged.get(hit.chunkId);
    if (existing) {
      existing.bm25Rank = hit.rank;
      existing.bm25Score = hit.score;
      existing.matchedTerms = hit.matchedTerms;
      existing.rrfScore += contribution;
    } else {
      merged.set(hit.chunkId, {
        chunk,
        denseRank: null,
        denseScore: null,
        bm25Rank: hit.rank,
        bm25Score: hit.score,
        matchedTerms: hit.matchedTerms,
        rrfScore: contribution,
      });
    }
  }

  const list = Array.from(merged.values());
  list.sort((a, b) => {
    if (b.rrfScore !== a.rrfScore) return b.rrfScore - a.rrfScore;
    // Deterministic tie-breaker: prefer higher dense+bm25 presence, then chunkId
    const aDense = a.denseScore ?? -1;
    const bDense = b.denseScore ?? -1;
    if (bDense !== aDense) return bDense - aDense;
    return a.chunk.chunkId.localeCompare(b.chunk.chunkId);
  });

  return list.slice(0, topK).map((item, idx) => ({
    chunk: item.chunk,
    denseRank: item.denseRank,
    denseScore: item.denseScore,
    bm25Rank: item.bm25Rank,
    bm25Score: item.bm25Score,
    matchedTerms: item.matchedTerms,
    rrfScore: Number(item.rrfScore.toFixed(6)),
    rerankerScore: null,
    finalRank: idx + 1,
  }));
}
