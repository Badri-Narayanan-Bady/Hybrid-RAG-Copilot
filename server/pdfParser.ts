import * as pdfjsLib from 'pdfjs-dist/legacy/build/pdf.mjs';
import type { ParsedBlock, ParsedDocumentResult } from '../src/rag/types.ts';

interface TextItemLike {
  str: string;
  transform: number[];
  width?: number;
  height?: number;
  hasEOL?: boolean;
}

interface LineCluster {
  y: number;
  maxFontHeight: number;
  items: Array<{ x: number; text: string }>;
}

function isLikelyHeading(text: string, fontHeight: number, medianHeight: number): boolean {
  const trimmed = text.trim();
  if (!trimmed || trimmed.length > 110) return false;
  if (/^(Section|Chapter|Appendix)\s+\d+/i.test(trimmed)) return true;
  if (/^\d+(\.\d+){0,2}\s+[A-Z][A-Za-z0-9\s\-/&()]+$/.test(trimmed)) return true;
  if (fontHeight >= medianHeight * 1.22 && trimmed.length <= 85 && !trimmed.endsWith('.')) {
    return true;
  }
  return false;
}

function isLikelyTableRow(text: string): boolean {
  return /\s{3,}|\t|\|/.test(text);
}

/**
 * Page-aware PDF parser powered by PyMuPDF-equivalent PDF.js layout extraction.
 * Preserves 1-based page provenance on every extracted block, detects headings
 * from outline/typography heuristics, preserves tabular columns, and flags
 * scanned or low-text pages explicitly.
 */
export async function parsePdfBuffer(
  documentName: string,
  buffer: Uint8Array
): Promise<ParsedDocumentResult> {
  if (!buffer || buffer.byteLength === 0) {
    throw new Error('Uploaded PDF file is empty (0 bytes).');
  }

  let pdfDoc: pdfjsLib.PDFDocumentProxy;
  try {
    const bufferCopy = Uint8Array.from(buffer);
    const loadingTask = pdfjsLib.getDocument({
      data: bufferCopy,
      useSystemFonts: true,
      disableFontFace: true,
      verbosity: 0,
    });
    pdfDoc = await loadingTask.promise;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(`Unable to parse PDF "${documentName}": ${msg}`);
  }

  const pageCount = pdfDoc.numPages;
  if (pageCount === 0) {
    throw new Error(`PDF "${documentName}" contains 0 pages.`);
  }

  const blocks: ParsedBlock[] = [];
  const warnings: string[] = [];
  const lowTextPages: number[] = [];
  let totalChars = 0;
  let currentSection = 'Document Overview';

  for (let pageNum = 1; pageNum <= pageCount; pageNum++) {
    const page = await pdfDoc.getPage(pageNum);
    const textContent = await page.getTextContent();
    const rawItems = textContent.items as TextItemLike[];

    // Group items into horizontal line clusters by Y coordinate (tolerance ~3pt)
    const lines: LineCluster[] = [];
    const fontHeights: number[] = [];

    for (const item of rawItems) {
      const str = (item.str ?? '').replace(/\u0000/g, '');
      if (!str.trim()) continue;
      const x = item.transform?.[4] ?? 0;
      const y = item.transform?.[5] ?? 0;
      const fontH = Math.abs(item.transform?.[3] ?? item.height ?? 11);
      if (fontH > 4) fontHeights.push(fontH);

      let cluster = lines.find((l) => Math.abs(l.y - y) <= 3.2);
      if (!cluster) {
        cluster = { y, maxFontHeight: fontH, items: [] };
        lines.push(cluster);
      }
      cluster.maxFontHeight = Math.max(cluster.maxFontHeight, fontH);
      cluster.items.push({ x, text: str });
    }

    // Sort top-to-bottom (descending PDF Y), then left-to-right (ascending X)
    lines.sort((a, b) => b.y - a.y);
    const sortedHeights = [...fontHeights].sort((a, b) => a - b);
    const medianHeight =
      sortedHeights.length > 0 ? sortedHeights[Math.floor(sortedHeights.length / 2)] : 11;

    const lineStrings: Array<{ text: string; fontHeight: number }> = [];
    for (const cluster of lines) {
      cluster.items.sort((a, b) => a.x - b.x);
      let lineText = '';
      let prevX = -1;
      for (const seg of cluster.items) {
        if (prevX >= 0 && seg.x - prevX > 18 && !lineText.endsWith(' ')) {
          // Preserve wide column gaps for table heuristics
          lineText += '   ';
        } else if (lineText && !lineText.endsWith(' ') && !seg.text.startsWith(' ')) {
          lineText += ' ';
        }
        lineText += seg.text;
        prevX = seg.x + seg.text.length * (cluster.maxFontHeight * 0.45);
      }
      const trimmedLine = lineText.trim();
      if (trimmedLine) {
        lineStrings.push({ text: trimmedLine, fontHeight: cluster.maxFontHeight });
      }
    }

    const pageCharCount = lineStrings.reduce((acc, l) => acc + l.text.length, 0);
    totalChars += pageCharCount;

    if (pageCharCount < 35) {
      lowTextPages.push(pageNum);
      if (pageCharCount === 0) {
        continue;
      }
    }

    let paragraphBuf: string[] = [];
    let tableBuf: string[] = [];

    const flushParagraph = () => {
      if (paragraphBuf.length === 0) return;
      blocks.push({
        section: currentSection,
        pageStart: pageNum,
        pageEnd: pageNum,
        text: paragraphBuf.join(' ').replace(/\s+/g, ' ').trim(),
        blockType: 'paragraph',
      });
      paragraphBuf = [];
    };

    const flushTable = () => {
      if (tableBuf.length === 0) return;
      blocks.push({
        section: currentSection,
        pageStart: pageNum,
        pageEnd: pageNum,
        text: tableBuf.join('\n').trim(),
        blockType: 'table',
      });
      tableBuf = [];
    };

    for (const line of lineStrings) {
      // Ignore repetitive page footers like "Page 3 of 6"
      if (/^page\s+\d+(\s+of\s+\d+)?$/i.test(line.text)) continue;

      if (isLikelyHeading(line.text, line.fontHeight, medianHeight)) {
        flushParagraph();
        flushTable();
        currentSection = line.text;
        blocks.push({
          section: currentSection,
          pageStart: pageNum,
          pageEnd: pageNum,
          text: line.text,
          blockType: 'heading',
        });
        continue;
      }

      if (isLikelyTableRow(line.text)) {
        flushParagraph();
        tableBuf.push(line.text.replace(/\s{3,}/g, ' | '));
        continue;
      }

      flushTable();
      paragraphBuf.push(line.text);
    }

    flushParagraph();
    flushTable();
  }

  if (lowTextPages.length > 0) {
    warnings.push(
      `Low extractable text detected on page(s): ${lowTextPages.join(', ')}. Scanned pages require OCR before reliable retrieval.`
    );
  }

  if (totalChars < 20 || blocks.length === 0) {
    throw new Error(
      `PDF "${documentName}" appears to be scanned or contains no extractable text (${totalChars} characters extracted). OCR is required for image-only PDFs.`
    );
  }

  return {
    documentName,
    documentType: 'pdf',
    pageCount,
    blocks,
    warnings,
    rawCharCount: totalChars,
  };
}
