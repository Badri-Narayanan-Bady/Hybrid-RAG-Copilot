import { tokenizeTechnicalText } from './tokenizer.ts';

export interface VectorSearchHit {
  chunkId: string;
  score: number;
  rank: number;
}

export interface SerializedVectorStore {
  dimension: number;
  embeddingEngine: string;
  entries: Array<{
    chunkId: string;
    vector: number[];
  }>;
}

export function normalizeVector(vec: number[]): number[] {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) {
    normSq += vec[i] * vec[i];
  }
  if (normSq === 0) return vec.slice();
  const invNorm = 1 / Math.sqrt(normSq);
  const out = new Array<number>(vec.length);
  for (let i = 0; i < vec.length; i++) {
    out[i] = vec[i] * invNorm;
  }
  return out;
}

export function dotProduct(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < len; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

/**
 * Deterministic CPU-only 384-d Dense Semantic Feature Projection embedder.
 * Used strictly as a fallback when no external embedding model (Gemini / Ollama)
 * is configured on the server. Uses multi-probe feature hashing over technical tokens,
 * word bigrams, and character 3/4-grams with L2 normalization.
 */
export function computeLocalDenseEmbedding(text: string, dimension = 384): number[] {
  const vec = new Array<number>(dimension).fill(0);
  const normalized = text.toLowerCase().trim();
  if (!normalized) return vec;

  const tokens = tokenizeTechnicalText(normalized);

  const projectFeature = (feature: string, weight: number) => {
    let h1 = 0x811c9dc5;
    let h2 = 0x9e3779b9;
    for (let i = 0; i < feature.length; i++) {
      const c = feature.charCodeAt(i);
      h1 ^= c;
      h1 = Math.imul(h1, 0x01000193);
      h2 ^= c + (i * 31);
      h2 = Math.imul(h2, 0x85ebca6b);
    }
    const idx1 = (h1 >>> 0) % dimension;
    const idx2 = (h2 >>> 0) % dimension;
    const sign1 = ((h1 >>> 31) & 1) === 0 ? 1 : -1;
    const sign2 = ((h2 >>> 31) & 1) === 0 ? 1 : -1;
    vec[idx1] += sign1 * weight;
    vec[idx2] += sign2 * weight * 0.7;
  };

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    projectFeature(`t:${tok}`, 1.4);

    // Bigram context for semantic phrase proximity
    if (i + 1 < tokens.length) {
      projectFeature(`bg:${tok}_${tokens[i + 1]}`, 1.0);
    }

    // Character n-grams for morphological similarity (e.g., encrypt/encryption, install/installation)
    if (tok.length >= 4) {
      for (let j = 0; j <= tok.length - 3; j++) {
        projectFeature(`c3:${tok.slice(j, j + 3)}`, 0.35);
      }
      if (tok.length >= 5) {
        for (let j = 0; j <= tok.length - 4; j++) {
          projectFeature(`c4:${tok.slice(j, j + 4)}`, 0.4);
        }
      }
    }
  }

  return normalizeVector(vec);
}

/**
 * In-memory & JSON-persisted Dense Vector Store using normalized inner-product
 * cosine similarity.
 */
export class DenseVectorStore {
  private dimension: number;
  private embeddingEngine: string;
  private vectors = new Map<string, number[]>();

  constructor(dimension = 384, embeddingEngine = 'local-dense-384d-projection') {
    this.dimension = dimension;
    this.embeddingEngine = embeddingEngine;
  }

  public getDimension(): number {
    return this.dimension;
  }

  public getEmbeddingEngine(): string {
    return this.embeddingEngine;
  }

  public setEngineInfo(embeddingEngine: string, dimension: number): void {
    this.embeddingEngine = embeddingEngine;
    this.dimension = dimension;
  }

  public upsert(chunkId: string, embedding: number[]): void {
    const norm = normalizeVector(embedding);
    if (this.vectors.size === 0 && norm.length > 0) {
      this.dimension = norm.length;
    } else if (norm.length > 0 && norm.length !== this.dimension) {
      throw new Error(
        `Dimension mismatch in DenseVectorStore (${this.embeddingEngine}): expected ${this.dimension}d, received ${norm.length}d.`
      );
    }
    this.vectors.set(chunkId, norm);
  }

  public has(chunkId: string): boolean {
    return this.vectors.has(chunkId);
  }

  public delete(chunkId: string): void {
    this.vectors.delete(chunkId);
  }

  public clear(): void {
    this.vectors.clear();
  }

  public retainOnly(validChunkIds: Set<string>): void {
    for (const id of this.vectors.keys()) {
      if (!validChunkIds.has(id)) {
        this.vectors.delete(id);
      }
    }
  }

  public search(
    queryEmbedding: number[],
    topK = 20,
    allowedChunkIds?: Set<string>
  ): VectorSearchHit[] {
    if (this.vectors.size === 0 || queryEmbedding.length === 0) return [];
    const qNorm = normalizeVector(queryEmbedding);

    const hits: Array<{ chunkId: string; score: number }> = [];
    for (const [chunkId, vec] of this.vectors.entries()) {
      if (allowedChunkIds && !allowedChunkIds.has(chunkId)) continue;
      if (vec.length !== qNorm.length) continue;
      const score = dotProduct(qNorm, vec);
      hits.push({ chunkId, score });
    }

    hits.sort((a, b) => {
      if (b.score !== a.score) return b.score - a.score;
      return a.chunkId.localeCompare(b.chunkId);
    });

    return hits.slice(0, topK).map((h, idx) => ({
      chunkId: h.chunkId,
      score: Number(h.score.toFixed(6)),
      rank: idx + 1,
    }));
  }

  public serialize(): SerializedVectorStore {
    const entries = Array.from(this.vectors.entries()).map(([chunkId, vector]) => ({
      chunkId,
      vector,
    }));
    return {
      dimension: this.dimension,
      embeddingEngine: this.embeddingEngine,
      entries,
    };
  }

  public static deserialize(data: SerializedVectorStore): DenseVectorStore {
    const store = new DenseVectorStore(
      data.dimension ?? 384,
      data.embeddingEngine ?? 'local-dense-384d-projection'
    );
    for (const entry of data.entries ?? []) {
      store.vectors.set(entry.chunkId, normalizeVector(entry.vector));
    }
    return store;
  }

  public get size(): number {
    return this.vectors.size;
  }
}
