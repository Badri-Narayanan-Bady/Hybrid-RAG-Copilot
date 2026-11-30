const STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'by', 'for', 'from',
  'has', 'have', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'or', 'that',
  'the', 'this', 'to', 'was', 'were', 'will', 'with', 'what', 'which', 'who',
  'whom', 'when', 'where', 'why', 'how', 'can', 'could', 'should', 'would',
  'do', 'does', 'did', 'into', 'than', 'then', 'there', 'their', 'these',
  'those', 'about', 'after', 'before', 'between', 'during', 'must', 'may',
]);

/**
 * Technical-aware normalization and tokenization pipeline.
 * Preserves compound technical identifiers, abbreviations, version numbers,
 * error codes, and symbols such as `C++`, `802.11`, `HTTP/2`, `E-4021`, `TLS-1.3`
 * while also emitting split sub-tokens when helpful for partial recall.
 */
export function tokenizeTechnicalText(text: string): string[] {
  if (!text) return [];
  const tokens: string[] = [];

  // Match technical identifiers, compound codes, versions, protocols, or regular words
  const rawMatches = text
    .toLowerCase()
    .match(/[a-z0-9]+(?:[+\-_./:#][a-z0-9+]+)*|[a-z0-9]+\+\+/g);

  if (!rawMatches) return [];

  for (const raw of rawMatches) {
    const cleaned = raw.replace(/^[._:/-]+|[._:/-]+$/g, '');
    if (!cleaned) continue;

    const isCompound = /[+\-_./:#]/.test(cleaned);
    if (!STOPWORDS.has(cleaned)) {
      tokens.push(cleaned);
    }

    // For compound tokens like `http/2`, `e-4021`, `802.11ax`, `aes-256-gcm`,
    // keep the exact compound token AND emit informative sub-parts.
    if (isCompound) {
      const parts = cleaned.split(/[/_:-]+/).filter(Boolean);
      if (parts.length > 1) {
        for (const part of parts) {
          if (part.length >= 2 && !STOPWORDS.has(part) && part !== cleaned) {
            tokens.push(part);
          }
        }
      }
      // Special preservation for C++ -> also keep c++ exact, avoid losing ++
      if (cleaned.includes('++')) {
        tokens.push(cleaned);
      }
    }
  }

  return tokens;
}

export function estimateTokenCount(text: string): number {
  if (!text.trim()) return 0;
  // Blend word count and character-based heuristic (~4 chars/token)
  const words = text.trim().split(/\s+/).length;
  const charEstimate = Math.ceil(text.length / 4);
  return Math.max(words, Math.round((words + charEstimate) / 2));
}
