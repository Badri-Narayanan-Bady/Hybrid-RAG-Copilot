import 'dotenv/config';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { createApp } from '../server.ts';

export const config = {
  api: {
    bodyParser: false,
  },
};

export function normalizeVercelRequestUrl(rawUrl: string | undefined): string {
  const input = rawUrl || '/api';
  try {
    const parsed = new URL(input, 'http://localhost');
    if (parsed.searchParams.has('__vercel_path')) {
      const subPath = (parsed.searchParams.get('__vercel_path') || '').replace(/^\/+/, '');
      parsed.searchParams.delete('__vercel_path');
      const qs = parsed.searchParams.toString();
      const targetPath = subPath ? `/api/${subPath}` : '/api';
      return qs ? `${targetPath}?${qs}` : targetPath;
    }
    if (parsed.pathname === '/api/index') {
      const qs = parsed.searchParams.toString();
      return qs ? `/api?${qs}` : '/api';
    }
    return input;
  } catch {
    return input;
  }
}

let cachedAppPromise: ReturnType<typeof createApp> | null = null;

export function resetServerlessAppCacheForTests(): void {
  cachedAppPromise = null;
}

function getServerlessApp() {
  if (!cachedAppPromise) {
    cachedAppPromise = createApp({ serverless: true }).catch((err) => {
      cachedAppPromise = null;
      throw err;
    });
  }
  return cachedAppPromise;
}

export default async function handler(req: IncomingMessage, res: ServerResponse): Promise<void> {
  req.url = normalizeVercelRequestUrl(req.url);
  const { app } = await getServerlessApp();
  await new Promise<void>((resolve) => {
    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      res.removeListener('finish', done);
      res.removeListener('close', done);
      res.removeListener('error', done);
      resolve();
    };
    res.on('finish', done);
    res.on('close', done);
    res.on('error', done);
    app(req as Parameters<typeof app>[0], res as Parameters<typeof app>[1]);
    if (res.writableEnded) {
      done();
    }
  });
}
