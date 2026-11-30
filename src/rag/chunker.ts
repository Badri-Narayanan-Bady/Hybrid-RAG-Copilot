import { estimateTokenCount } from './tokenizer.ts';
import type { ChunkMetadata, DocumentType, ParsedBlock } from './types.ts';

export interface ChunkerConfig {
  targetTokens: number;
  overlapTokens: number;
  minTokens: number;
  maxTokens: number;
}

export const DEFAULT_CHUNKER_CONFIG: ChunkerConfig = {
  targetTokens: 800,
  overlapTokens: 120,
  minTokens: 80,
  maxTokens: 1100,
};

/**
 * Deterministic 32-char FNV-1a / multi-lane fingerprint suitable for pure browser+node code
 * without Node crypto dependency in shared pure modules.
 */
export function deterministicFingerprint(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch + (i & 0xff);
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  const part1 = (h1 >>> 0).toString(16).padStart(8, '0');
  const part2 = (h2 >>> 0).toString(16).padStart(8, '0');
  return `${part1}${part2}`;
}

interface WorkingUnit {
  section: string;
  pageStart: number | null;
  pageEnd: number | null;
  text: string;
  blockType: ParsedBlock['blockType'];
}

function splitLargeTableKeepingHeader(block: ParsedBlock, maxTokens: number): WorkingUnit[] {
  const lines = block.text.split('\n').filter((l) => l.trim().length > 0);
  if (lines.length <= 3) {
    return [{ ...block }];
  }
  const headerLines = lines.slice(0, 2);
  const headerText = headerLines.join('\n');
  const headerTokens = estimateTokenCount(headerText);
  const rows = lines.slice(2);

  const units: WorkingUnit[] = [];
  let currentRows: string[] = [];
  let currentTokens = headerTokens;

  for (const row of rows) {
    const rowTokens = estimateTokenCount(row);
    if (currentRows.length > 0 && currentTokens + rowTokens > maxTokens) {
      units.push({
        section: block.section,
        pageStart: block.pageStart,
        pageEnd: block.pageEnd,
        text: `${headerText}\n${currentRows.join('\n')}`,
        blockType: 'table',
      });
      currentRows = [row];
      currentTokens = headerTokens + rowTokens;
    } else {
      currentRows.push(row);
      currentTokens += rowTokens;
    }
  }

  if (currentRows.length > 0) {
    units.push({
      section: block.section,
      pageStart: block.pageStart,
      pageEnd: block.pageEnd,
      text: `${headerText}\n${currentRows.join('\n')}`,
      blockType: 'table',
    });
  }

  return units;
}

function splitOversizedUnit(unit: WorkingUnit, maxTokens: number): WorkingUnit[] {
  if (estimateTokenCount(unit.text) <= maxTokens) {
    return [unit];
  }
  if (unit.blockType === 'table') {
    return splitLargeTableKeepingHeader(unit, maxTokens);
  }

  // Split by lines or sentences cleanly
  const segments =
    unit.blockType === 'list' || unit.blockType === 'code'
      ? unit.text.split('\n')
      : unit.text.split(/(?<=[.!?])\s+(?=[A-Z0-9[(])/);

  const parts: WorkingUnit[] = [];
  let buffer: string[] = [];
  let bufferTokens = 0;

  for (const seg of segments) {
    const segTrimmed = seg.trim();
    if (!segTrimmed) continue;
    const segTokens = estimateTokenCount(segTrimmed);

    if (buffer.length > 0 && bufferTokens + segTokens > maxTokens) {
      parts.push({
        ...unit,
        text: buffer.join(unit.blockType === 'list' || unit.blockType === 'code' ? '\n' : ' '),
      });
      buffer = [segTrimmed];
      bufferTokens = segTokens;
    } else {
      buffer.push(segTrimmed);
      bufferTokens += segTokens;
    }
  }

  if (buffer.length > 0) {
    parts.push({
      ...unit,
      text: buffer.join(unit.blockType === 'list' || unit.blockType === 'code' ? '\n' : ' '),
    });
  }

  // Hard word-level split safeguard if a single segment exceeds maxTokens
  const finalParts: WorkingUnit[] = [];
  for (const part of parts) {
    if (estimateTokenCount(part.text) <= maxTokens) {
      finalParts.push(part);
      continue;
    }
    const words = part.text.split(/\s+/);
    let slice: string[] = [];
    for (const w of words) {
      slice.push(w);
      if (estimateTokenCount(slice.join(' ')) >= Math.floor(maxTokens * 0.85)) {
        finalParts.push({ ...part, text: slice.join(' ') });
        slice = [];
      }
    }
    if (slice.length > 0) {
      finalParts.push({ ...part, text: slice.join(' ') });
    }
  }

  return finalParts;
}

function mergePageRange(
  aStart: number | null,
  aEnd: number | null,
  bStart: number | null,
  bEnd: number | null
): { pageStart: number | null; pageEnd: number | null } {
  const nums = [aStart, aEnd, bStart, bEnd].filter((n): n is number => n !== null);
  if (nums.length === 0) return { pageStart: null, pageEnd: null };
  return {
    pageStart: Math.min(...nums),
    pageEnd: Math.max(...nums),
  };
}

function sectionGroupKey(section: string): string {
  const parts = section.split(' > ');
  return parts.slice(0, 2).join(' > ');
}

function extractOverlapTail(units: WorkingUnit[], overlapTokens: number): WorkingUnit[] {
  if (overlapTokens <= 0 || units.length === 0) return [];
  const tail: WorkingUnit[] = [];
  let accTokens = 0;

  for (let i = units.length - 1; i >= 0; i--) {
    const u = units[i];
    if (u.blockType === 'heading') continue;
    const t = estimateTokenCount(u.text);
    if (accTokens + t <= overlapTokens) {
      tail.unshift(u);
      accTokens += t;
    } else if (tail.length === 0) {
      // Take trailing sentence/words from the last unit up to overlapTokens
      const words = u.text.split(/\s+/);
      const keepWords = Math.max(12, Math.min(words.length, Math.floor(overlapTokens * 0.8)));
      const excerpt = words.slice(-keepWords).join(' ');
      tail.unshift({ ...u, text: excerpt });
      break;
    } else {
      break;
    }
  }

  return tail;
}

/**
 * Structure-aware recursive chunker.
 * Respects section boundaries (H1 > H2), paragraph/list/table/code boundaries,
 * preserves page provenance (`pageStart`..`pageEnd`), and maintains configurable overlap.
 */
export function chunkParsedBlocks(params: {
  documentId: string;
  documentName: string;
  documentType: DocumentType;
  sourceHash: string;
  isSample: boolean;
  blocks: ParsedBlock[];
  config?: Partial<ChunkerConfig>;
}): ChunkMetadata[] {
  const cfg: ChunkerConfig = { ...DEFAULT_CHUNKER_CONFIG, ...params.config };
  const target = Math.max(120, cfg.targetTokens);
  const maxTokens = Math.max(target, cfg.maxTokens);
  const overlapTokens = Math.min(Math.floor(target * 0.4), Math.max(0, cfg.overlapTokens));
  const minTokens = Math.max(20, Math.min(cfg.minTokens, Math.floor(target * 0.5)));

  // Step 1: Normalize blocks and split any oversized individual blocks
  const atomicUnits: WorkingUnit[] = [];
  for (const b of params.blocks) {
    if (!b.text.trim()) continue;
    if (b.blockType === 'heading') {
      // Keep heading attached as a prefix to the section content
      atomicUnits.push({
        section: b.section,
        pageStart: b.pageStart,
        pageEnd: b.pageEnd,
        text: `[Section: ${b.section}]`,
        blockType: 'heading',
      });
      continue;
    }
    const splitUnits = splitOversizedUnit(
      {
        section: b.section,
        pageStart: b.pageStart,
        pageEnd: b.pageEnd,
        text: b.text.trim(),
        blockType: b.blockType,
      },
      maxTokens
    );
    atomicUnits.push(...splitUnits);
  }

  // Group into sections by H1 > H2 section key so unrelated sections don't merge
  const rawChunks: Array<{ units: WorkingUnit[]; section: string }> = [];
  let currentUnits: WorkingUnit[] = [];
  let currentTokens = 0;
  let currentGroupKey = '';
  let currentSection = 'Document Root';

  const flushChunk = () => {
    const nonHeadingUnits = currentUnits.filter((u) => u.blockType !== 'heading');
    if (nonHeadingUnits.length === 0) {
      currentUnits = [];
      currentTokens = 0;
      return;
    }
    rawChunks.push({
      units: [...currentUnits],
      section: nonHeadingUnits[0].section || currentSection,
    });
  };

  for (const unit of atomicUnits) {
    const unitGroup = sectionGroupKey(unit.section);
    const unitTokens = estimateTokenCount(unit.text);

    // Do not merge across distinct H1 > H2 sections
    if (currentUnits.length > 0 && unitGroup !== currentGroupKey) {
      flushChunk();
      currentUnits = [unit];
      currentTokens = unitTokens;
      currentGroupKey = unitGroup;
      currentSection = unit.section;
      continue;
    }

    // If adding this unit exceeds target (and we already meet minTokens), flush with overlap
    if (
      currentUnits.length > 0 &&
      currentTokens + unitTokens > target &&
      currentTokens >= minTokens
    ) {
      const overlap = extractOverlapTail(currentUnits, overlapTokens);
      flushChunk();
      currentUnits = [...overlap, unit];
      currentTokens = currentUnits.reduce((sum, u) => sum + estimateTokenCount(u.text), 0);
      currentGroupKey = unitGroup;
      currentSection = unit.section;
      continue;
    }

    if (currentUnits.length === 0) {
      currentGroupKey = unitGroup;
      currentSection = unit.section;
    } else if (unit.blockType !== 'heading') {
      currentSection = unit.section;
    }

    currentUnits.push(unit);
    currentTokens += unitTokens;
  }

  flushChunk();

  // Merge tiny trailing chunks into previous chunk if same section group and under maxTokens
  const consolidated: Array<{ units: WorkingUnit[]; section: string }> = [];
  for (const rc of rawChunks) {
    const text = rc.units.map((u) => u.text).join('\n\n').trim();
    const tokens = estimateTokenCount(text);
    if (
      consolidated.length > 0 &&
      tokens < minTokens &&
      sectionGroupKey(consolidated[consolidated.length - 1].section) === sectionGroupKey(rc.section)
    ) {
      const prev = consolidated[consolidated.length - 1];
      const prevText = prev.units.map((u) => u.text).join('\n\n').trim();
      if (estimateTokenCount(prevText) + tokens <= maxTokens) {
        prev.units.push(...rc.units.filter((u) => u.blockType !== 'heading'));
        continue;
      }
    }
    consolidated.push(rc);
  }

  // Finalize ChunkMetadata with deterministic chunk IDs and preserved page ranges
  const chunks: ChunkMetadata[] = [];
  consolidated.forEach((entry, idx) => {
    const content = entry.units.map((u) => u.text).join('\n\n').trim();
    if (!content) return;

    let pageStart: number | null = null;
    let pageEnd: number | null = null;
    for (const u of entry.units) {
      const merged = mergePageRange(pageStart, pageEnd, u.pageStart, u.pageEnd);
      pageStart = merged.pageStart;
      pageEnd = merged.pageEnd;
    }

    const contentFingerprint = deterministicFingerprint(content);
    const chunkId = `${params.documentId}_c${idx}_${contentFingerprint}`;

    chunks.push({
      documentId: params.documentId,
      documentName: params.documentName,
      documentType: params.documentType,
      chunkId,
      section: entry.section,
      pageStart,
      pageEnd,
      chunkIndex: idx,
      content,
      sourceHash: params.sourceHash,
      tokenEstimate: estimateTokenCount(content),
      isSample: params.isSample,
    });
  });

  return chunks;
}
