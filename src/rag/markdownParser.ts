import type { ParsedBlock, ParsedDocumentResult } from './types.ts';

interface HeadingFrame {
  level: number;
  title: string;
}

/**
 * Structure-aware Markdown parser that preserves heading hierarchy,
 * tables, lists, fenced code blocks, and paragraphs.
 * Page numbers are explicitly set to null (unavailable for Markdown).
 */
export function parseMarkdownDocument(documentName: string, content: string): ParsedDocumentResult {
  const normalized = content.replace(/\r\n/g, '\n');
  const lines = normalized.split('\n');
  const blocks: ParsedBlock[] = [];
  const headingStack: HeadingFrame[] = [];
  const warnings: string[] = [];

  let i = 0;
  let currentParagraph: string[] = [];

  const getCurrentSection = (): string => {
    if (headingStack.length === 0) return 'Document Root';
    return headingStack.map((h) => h.title).join(' > ');
  };

  const flushParagraph = () => {
    if (currentParagraph.length === 0) return;
    const text = currentParagraph.join(' ').replace(/\s+/g, ' ').trim();
    if (text) {
      blocks.push({
        section: getCurrentSection(),
        pageStart: null,
        pageEnd: null,
        text,
        blockType: 'paragraph',
      });
    }
    currentParagraph = [];
  };

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    // Blank line ends paragraph
    if (!trimmed) {
      flushParagraph();
      i++;
      continue;
    }

    // Fenced code block ```
    if (trimmed.startsWith('```')) {
      flushParagraph();
      const fenceLang = trimmed.slice(3).trim();
      const codeLines: string[] = [line];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) {
        codeLines.push(lines[i]);
        i++;
      }
      blocks.push({
        section: getCurrentSection(),
        pageStart: null,
        pageEnd: null,
        text: codeLines.join('\n').trim(),
        blockType: 'code',
      });
      if (!fenceLang && codeLines.length === 2) {
        // empty fence ignored safely
      }
      continue;
    }

    // ATX Heading (# .. ######)
    const headingMatch = trimmed.match(/^(#{1,6})\s+(.+?)(?:\s+#+)?$/);
    if (headingMatch) {
      flushParagraph();
      const level = headingMatch[1].length;
      const title = headingMatch[2].trim();
      while (headingStack.length > 0 && headingStack[headingStack.length - 1].level >= level) {
        headingStack.pop();
      }
      headingStack.push({ level, title });
      blocks.push({
        section: getCurrentSection(),
        pageStart: null,
        pageEnd: null,
        text: title,
        blockType: 'heading',
      });
      i++;
      continue;
    }

    // Markdown table block (header | separator | rows)
    if (
      trimmed.includes('|') &&
      i + 1 < lines.length &&
      /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(lines[i + 1])
    ) {
      flushParagraph();
      const tableLines: string[] = [lines[i], lines[i + 1]];
      i += 2;
      while (i < lines.length && lines[i].trim().includes('|') && lines[i].trim() !== '') {
        tableLines.push(lines[i]);
        i++;
      }
      blocks.push({
        section: getCurrentSection(),
        pageStart: null,
        pageEnd: null,
        text: tableLines.join('\n').trim(),
        blockType: 'table',
      });
      continue;
    }

    // Bullet or numbered list block
    if (/^([-*+]\s+|\d+\.\s+)/.test(trimmed)) {
      flushParagraph();
      const listLines: string[] = [line];
      i++;
      while (
        i < lines.length &&
        lines[i].trim() !== '' &&
        (/^([-*+]\s+|\d+\.\s+)/.test(lines[i].trim()) || /^\s{2,}\S/.test(lines[i]))
      ) {
        listLines.push(lines[i]);
        i++;
      }
      blocks.push({
        section: getCurrentSection(),
        pageStart: null,
        pageEnd: null,
        text: listLines.join('\n').trim(),
        blockType: 'list',
      });
      continue;
    }

    currentParagraph.push(trimmed);
    i++;
  }

  flushParagraph();

  const rawCharCount = content.trim().length;
  if (rawCharCount === 0 || blocks.length === 0) {
    warnings.push('Markdown document contains no extractable text.');
  }

  return {
    documentName,
    documentType: 'md',
    pageCount: null,
    blocks,
    warnings,
    rawCharCount,
  };
}
