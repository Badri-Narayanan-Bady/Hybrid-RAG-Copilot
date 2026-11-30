import { tokenizeTechnicalText } from './tokenizer.ts';
import type { ChunkMetadata } from './types.ts';

export interface BM25SerializedIndex {
  k1: number;
  b: number;
  docCount: number;
  avgDocLen: number;
  chunkIds: string[];
  docLengths: number[];
  termDocFreq: Record<string, number>;
  postings: Record<string, Array<[number, number]>>; // term -> [docIdx, tf][]
}

export interface BM25SearchHit {
  chunkId: string;
  score: number;
  rank: number;
  matchedTerms: string[];
}

/**
 * Genuine Okapi BM25 sparse retriever operating over tokenized technical chunks.
 */
export class BM25Index {
  private k1: number;
  private b: number;
  private chunkIds: string[] = [];
  private docLengths: number[] = [];
  private avgDocLen = 0;
  private termDocFreq = new Map<string, number>();
  private postings = new Map<string, Array<[number, number]>>();

  constructor(k1 = 1.5, b = 0.75) {
    this.k1 = k1;
    this.b = b;
  }

  public build(chunks: ChunkMetadata[]): void {
    this.chunkIds = [];
    this.docLengths = [];
    this.termDocFreq.clear();
    this.postings.clear();

    let totalLen = 0;
    for (let docIdx = 0; docIdx < chunks.length; docIdx++) {
      const chunk = chunks[docIdx];
      // Include section metadata lightly in sparse text so section titles remain searchable
      const tokens = tokenizeTechnicalText(`${chunk.section} ${chunk.content}`);
      this.chunkIds.push(chunk.chunkId);
      this.docLengths.push(tokens.length);
      totalLen += tokens.length;

      const tfMap = new Map<string, number>();
      for (const tok of tokens) {
        tfMap.set(tok, (tfMap.get(tok) ?? 0) + 1);
      }

      for (const [term, tf] of tfMap.entries()) {
        this.termDocFreq.set(term, (this.termDocFreq.get(term) ?? 0) + 1);
        let list = this.postings.get(term);
        if (!list) {
          list = [];
          this.postings.set(term, list);
        }
        list.push([docIdx, tf]);
      }
    }

    this.avgDocLen = chunks.length > 0 ? totalLen / chunks.length : 0;
  }

  public search(
    query: string,
    topK = 20,
    allowedChunkIds?: Set<string>
  ): BM25SearchHit[] {
    const N = this.chunkIds.length;
    if (N === 0 || !query.trim()) return [];

    const queryTokens = tokenizeTechnicalText(query);
    if (queryTokens.length === 0) return [];

    const queryTermWeights = new Map<string, number>();
    for (const qt of queryTokens) {
      queryTermWeights.set(qt, (queryTermWeights.get(qt) ?? 0) + 1);
    }

    const scores = new Float64Array(N);
    const matchedByDoc = new Map<number, Set<string>>();
    const avgDl = this.avgDocLen > 0 ? this.avgDocLen : 1;

    for (const [term, qWeight] of queryTermWeights.entries()) {
      const df = this.termDocFreq.get(term);
      if (!df) continue;
      const plist = this.postings.get(term);
      if (!plist) continue;

      const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));

      for (let i = 0; i < plist.length; i++) {
        const [docIdx, tf] = plist[i];
        const dl = this.docLengths[docIdx];
        const denom = tf + this.k1 * (1 - this.b + this.b * (dl / avgDl));
        const termScore = idf * ((tf * (this.k1 + 1)) / denom);
        scores[docIdx] += termScore * Math.min(2, 1 + 0.25 * (qWeight - 1));

        let mSet = matchedByDoc.get(docIdx);
        if (!mSet) {
          mSet = new Set<string>();
          matchedByDoc.set(docIdx, mSet);
        }
        mSet.add(term);
      }
    }

    const hits: Array<{ chunkId: string; score: number; matchedTerms: string[] }> = [];
    for (let docIdx = 0; docIdx < N; docIdx++) {
      const score = scores[docIdx];
      if (score <= 0) continue;
      const chunkId = this.chunkIds[docIdx];
      if (allowedChunkIds && !allowedChunkIds.has(chunkId)) continue;
      hits.push({
        chunkId,
        score,
        matchedTerms: Array.from(matchedByDoc.get(docIdx) ?? []),
      });
    }

    hits.sort((a, b) => {
      if (b.score !== a.score) return b.score - a.score;
      return a.chunkId.localeCompare(b.chunkId);
    });

    return hits.slice(0, topK).map((h, idx) => ({
      chunkId: h.chunkId,
      score: Number(h.score.toFixed(6)),
      rank: idx + 1,
      matchedTerms: h.matchedTerms,
    }));
  }

  public serialize(): BM25SerializedIndex {
    return {
      k1: this.k1,
      b: this.b,
      docCount: this.chunkIds.length,
      avgDocLen: this.avgDocLen,
      chunkIds: this.chunkIds,
      docLengths: this.docLengths,
      termDocFreq: Object.fromEntries(this.termDocFreq.entries()),
      postings: Object.fromEntries(this.postings.entries()),
    };
  }

  public static deserialize(data: BM25SerializedIndex): BM25Index {
    const idx = new BM25Index(data.k1 ?? 1.5, data.b ?? 0.75);
    idx.chunkIds = data.chunkIds ?? [];
    idx.docLengths = data.docLengths ?? [];
    idx.avgDocLen = data.avgDocLen ?? 0;
    idx.termDocFreq = new Map(Object.entries(data.termDocFreq ?? {}));
    idx.postings = new Map(Object.entries(data.postings ?? {}));
    return idx;
  }

  public get size(): number {
    return this.chunkIds.length;
  }
}
