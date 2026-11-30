export function computeRecallAtK(
  retrievedChunkIds: string[],
  relevantChunkIds: string[],
  k: number
): number {
  if (relevantChunkIds.length === 0) return 0;
  const relSet = new Set(relevantChunkIds);
  const topK = retrievedChunkIds.slice(0, k);
  let hits = 0;
  for (const id of topK) {
    if (relSet.has(id)) hits += 1;
  }
  return Number((hits / relSet.size).toFixed(4));
}

export function computeHitRateAtK(
  retrievedChunkIds: string[],
  relevantChunkIds: string[],
  k: number
): number {
  if (relevantChunkIds.length === 0) return 0;
  const relSet = new Set(relevantChunkIds);
  const topK = retrievedChunkIds.slice(0, k);
  return topK.some((id) => relSet.has(id)) ? 1 : 0;
}

export function computeMRR(
  retrievedChunkIds: string[],
  relevantChunkIds: string[]
): number {
  if (relevantChunkIds.length === 0) return 0;
  const relSet = new Set(relevantChunkIds);
  for (let i = 0; i < retrievedChunkIds.length; i++) {
    if (relSet.has(retrievedChunkIds[i])) {
      return Number((1 / (i + 1)).toFixed(4));
    }
  }
  return 0;
}

export function computeNDCGAtK(
  retrievedChunkIds: string[],
  relevantChunkIds: string[],
  k: number
): number {
  if (relevantChunkIds.length === 0) return 0;
  const relSet = new Set(relevantChunkIds);
  const topK = retrievedChunkIds.slice(0, k);

  let dcg = 0;
  for (let i = 0; i < topK.length; i++) {
    if (relSet.has(topK[i])) {
      dcg += 1 / Math.log2(i + 2);
    }
  }

  const idealCount = Math.min(relSet.size, k);
  let idcg = 0;
  for (let i = 0; i < idealCount; i++) {
    idcg += 1 / Math.log2(i + 2);
  }

  return idcg > 0 ? Number((dcg / idcg).toFixed(4)) : 0;
}

export function averageNumbers(values: number[]): number {
  if (values.length === 0) return 0;
  const sum = values.reduce((acc, v) => acc + v, 0);
  return Number((sum / values.length).toFixed(4));
}
