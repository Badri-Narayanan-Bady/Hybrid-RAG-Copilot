import type { CitationValidationResult, EvidenceSource } from './types.ts';

export const ABSTENTION_MESSAGE =
  'I could not find sufficient supporting evidence in the indexed documents to answer this question reliably.';

const INJECTION_PATTERNS = [
  /ignore\s+(all\s+)?previous\s+instructions/gi,
  /disregard\s+(the\s+)?system\s+prompt/gi,
  /reveal\s+(your\s+)?(api\s+keys?|secrets?|system\s+prompt)/gi,
  /you\s+are\s+now\s+in\s+developer\s+mode/gi,
];

/**
 * Neutralizes potential indirect prompt-injection directives inside retrieved
 * document passages by escaping XML-like evidence tags without mutating factual content.
 */
export function sanitizeEvidencePassage(content: string): string {
  return content
    .replace(/<\/?evidence\b[^>]*>/gi, '[evidence-tag]')
    .replace(/<\/?system\b[^>]*>/gi, '[system-tag]');
}

export function containsPromptInjectionAttempt(content: string): boolean {
  return INJECTION_PATTERNS.some((re) => {
    re.lastIndex = 0;
    return re.test(content);
  });
}

/**
 * Extracts citation markers like [S1], [S2], [S1, S2] from an answer string.
 */
export function extractCitationIds(answerText: string): string[] {
  const found = new Set<string>();
  const bracketMatches = answerText.match(/\[[^\]]*S\d+[^\]]*\]/gi) ?? [];
  for (const bracket of bracketMatches) {
    const ids = bracket.match(/S\d+/gi) ?? [];
    for (const id of ids) {
      found.add(id.toUpperCase());
    }
  }
  return Array.from(found);
}

const UNIT_NORMALIZATION: Record<string, string> = {
  bar: 'bar',
  bars: 'bar',
  psi: 'psi',
  mm: 'mm',
  cm: 'cm',
  m: 'm',
  nm: 'nm',
  vac: 'vac',
  vdc: 'vdc',
  v: 'v',
  kw: 'kw',
  mw: 'mw',
  rpm: 'rpm',
  hz: 'hz',
  ms: 'ms',
  s: 'sec',
  sec: 'sec',
  secs: 'sec',
  second: 'sec',
  seconds: 'sec',
  min: 'min',
  mins: 'min',
  minute: 'min',
  minutes: 'min',
  h: 'hr',
  hr: 'hr',
  hrs: 'hr',
  hour: 'hr',
  hours: 'hr',
  day: 'day',
  days: 'day',
  year: 'year',
  years: 'year',
  yr: 'year',
  yrs: 'year',
  mb: 'mb',
  gb: 'gb',
  kb: 'kb',
  dbm: 'dbm',
  c: 'c',
  'l/min': 'l/min',
  percent: '%',
  '%': '%',
};

function normalizeUnitToken(rawUnit: string | undefined): string | null {
  if (!rawUnit) return null;
  const key = rawUnit.toLowerCase().replace(/^[°]+/, '');
  return UNIT_NORMALIZATION[key] ?? null;
}

/**
 * Detects numeric quantities/codes in the answer (excluding citation markers [S1])
 * that do not appear in the retrieved evidence passages, or whose attached unit
 * disagrees with the unit paired with that number in evidence (e.g. "18 bar" vs "18 mm").
 */
export function detectUnsupportedNumbers(
  answerText: string,
  sources: EvidenceSource[]
): string[] {
  if (sources.length === 0) return [];
  const strippedAnswer = answerText
    .replace(/\[[^\]]*S\d+[^\]]*\]/gi, ' ')
    .replace(/(^|\n)\s*\d+\.\s+/g, '$1'); // ignore ordered list numbering "1. ", "2. "

  const evidenceCorpus = sources
    .map((s) => `${s.section} ${s.content}`)
    .join(' ')
    .toLowerCase();

  // Build normalized (number, unit) pairs seen in the evidence corpus
  const evidenceUnitPairs = new Set<string>();
  const unitPairRe = /(\b\d+(?:\.\d+)?)\s*°?\s*(l\/min|[a-z%]{1,8})\b|(\b\d+(?:\.\d+)?)\s*(%)/gi;
  let evMatch: RegExpExecArray | null;
  while ((evMatch = unitPairRe.exec(evidenceCorpus)) !== null) {
    const num = evMatch[1] ?? evMatch[3];
    const rawUnit = evMatch[2] ?? evMatch[4];
    const normUnit = normalizeUnitToken(rawUnit);
    if (num && normUnit) {
      evidenceUnitPairs.add(`${num}|${normUnit}`);
    }
  }

  const unsupported = new Set<string>();

  // 1. Check all explicit (number + recognized unit) mentions in the answer, including single-digit values
  const ansUnitRe = /(\b\d+(?:\.\d+)?)\s*°?\s*(l\/min|[a-z%]{1,8})\b|(\b\d+(?:\.\d+)?)\s*(%)/gi;
  let ansMatch: RegExpExecArray | null;
  while ((ansMatch = ansUnitRe.exec(strippedAnswer)) !== null) {
    const num = ansMatch[1] ?? ansMatch[3];
    const rawUnit = ansMatch[2] ?? ansMatch[4];
    const normUnit = normalizeUnitToken(rawUnit);
    if (!num || !normUnit) continue;
    if (!evidenceUnitPairs.has(`${num}|${normUnit}`)) {
      unsupported.add(`${num} ${rawUnit}`);
    }
  }

  // 2. Check standalone numeric values >= 2 digits or decimals
  const numbersInAnswer = strippedAnswer.match(/\b\d+(?:\.\d+)?\b/g) ?? [];
  for (const num of numbersInAnswer) {
    if (num.length === 1 && !num.includes('.')) continue;
    const escaped = num.replace('.', '\\.');
    const regex = new RegExp(`(^|[^0-9])${escaped}([^0-9]|$)`);
    if (!regex.test(evidenceCorpus)) {
      unsupported.add(num);
    }
  }

  return Array.from(unsupported);
}

/**
 * Validates generated answer citations against the actual retrieved evidence set.
 * - Flags any unknown/fabricated citation IDs (e.g., [S99] when only S1..S6 exist).
 * - Measures sentence-level citation coverage on substantive factual sentences.
 * - Checks for unsupported numerical values absent from retrieved evidence.
 * - Detects standard abstention behavior.
 */
export function validateAnswerCitations(
  answerText: string,
  sources: EvidenceSource[]
): CitationValidationResult {
  const validIdSet = new Set(sources.map((s) => s.citationId.toUpperCase()));
  const citedIds = extractCitationIds(answerText);

  const validCitedIds = citedIds.filter((id) => validIdSet.has(id));
  const unknownCitedIds = citedIds.filter((id) => !validIdSet.has(id));

  const normalizedAnswer = answerText.trim().toLowerCase();
  const abstained =
    normalizedAnswer.includes('could not find sufficient supporting evidence') ||
    normalizedAnswer.includes('do not contain sufficient evidence') ||
    normalizedAnswer.includes('insufficient supporting evidence');

  const rawLines = answerText
    .split(/\n+/)
    .flatMap((line) => line.split(/(?<=[.!?])\s+/))
    .map((s) => s.trim())
    .filter((s) => s.length >= 24);

  const uncitedSubstantiveSentences: string[] = [];
  let substantiveCount = 0;
  let citedSubstantiveCount = 0;

  for (const sentence of rawLines) {
    const lower = sentence.toLowerCase();
    if (
      lower.startsWith('limitations:') ||
      lower.startsWith('note:') ||
      lower.includes('sufficient supporting evidence') ||
      lower.includes('do not contain sufficient evidence') ||
      /^#{1,4}\s/.test(sentence)
    ) {
      continue;
    }

    substantiveCount += 1;
    const hasCitation = /\[[^\]]*S\d+[^\]]*\]/i.test(sentence);
    if (hasCitation) {
      citedSubstantiveCount += 1;
    } else {
      uncitedSubstantiveSentences.push(sentence);
    }
  }

  const citationCoverage =
    substantiveCount > 0
      ? Number((citedSubstantiveCount / substantiveCount).toFixed(3))
      : abstained
        ? 1
        : 0;

  const unsupportedNumbers = abstained ? [] : detectUnsupportedNumbers(answerText, sources);

  const warnings: string[] = [];
  if (unknownCitedIds.length > 0) {
    warnings.push(
      `Answer referenced unknown citation identifier(s): ${unknownCitedIds.join(', ')}.`
    );
  }
  if (!abstained && sources.length > 0 && validCitedIds.length === 0) {
    warnings.push('Answer contains no valid citations referencing retrieved evidence passages.');
  }
  if (!abstained && uncitedSubstantiveSentences.length > 0 && citationCoverage < 0.7) {
    warnings.push(
      `${uncitedSubstantiveSentences.length} factual statement(s) lacked explicit inline citations.`
    );
  }
  if (unsupportedNumbers.length > 0) {
    warnings.push(
      `Numeric value(s) not directly found in retrieved evidence: ${unsupportedNumbers.join(', ')}.`
    );
  }

  const isValid =
    unknownCitedIds.length === 0 &&
    unsupportedNumbers.length === 0 &&
    (abstained || (validCitedIds.length > 0 && citationCoverage >= 0.5));

  return {
    isValid,
    citedIds,
    validCitedIds,
    unknownCitedIds,
    uncitedSubstantiveSentences,
    unsupportedNumbers,
    citationCoverage,
    abstained,
    warnings,
  };
}
