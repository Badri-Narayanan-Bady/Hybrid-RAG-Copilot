import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import type { StorageHealthDiagnostics } from '../src/rag/types.ts';

export interface WorkspaceStorageAdapter {
  readonly adapterName: string;
  verifyHealth(): { writable: boolean; reason?: string };
  getDiagnostics(): StorageHealthDiagnostics;
  ensureDir(dirPath: string): void;
  exists(targetPath: string): boolean;
  readText(targetPath: string): string;
  readBuffer(targetPath: string): Buffer;
  writeAtomic(targetPath: string, data: Uint8Array | string): void;
  deleteFile(targetPath: string): void;
  removeDirRecursive(targetPath: string): void;
  listEntries(dirPath: string): fs.Dirent[];
  sha256(data: Uint8Array | string): string;
}

/**
 * Atomic file write using a sibling temporary descriptor + fsync + atomic rename.
 */
export function atomicWriteFileSyncImpl(targetPath: string, data: Uint8Array | string): void {
  const dir = path.dirname(targetPath);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${targetPath}.tmp.${process.pid}.${crypto.randomBytes(4).toString('hex')}`;
  let fd: number | null = null;
  try {
    fd = fs.openSync(tmpPath, 'w', 0o600);
    if (typeof data === 'string') {
      fs.writeFileSync(fd, data, 'utf-8');
    } else {
      fs.writeFileSync(fd, data);
    }
    fs.fsyncSync(fd);
    fs.closeSync(fd);
    fd = null;
    fs.renameSync(tmpPath, targetPath);
  } catch (err) {
    if (fd !== null) {
      try {
        fs.closeSync(fd);
      } catch {
        // ignore close failure
      }
    }
    if (fs.existsSync(tmpPath)) {
      try {
        fs.unlinkSync(tmpPath);
      } catch {
        // ignore cleanup failure
      }
    }
    throw err;
  }
}

export class LocalDurableStorageAdapter implements WorkspaceStorageAdapter {
  readonly adapterName = 'local-atomic-fs';
  private readonly getRootFn: () => string;

  constructor(getRootFn: () => string) {
    this.getRootFn = getRootFn;
  }

  verifyHealth(): { writable: boolean; reason?: string } {
    try {
      const root = this.getRootFn();
      fs.mkdirSync(root, { recursive: true });
      const probe = path.join(root, `.healthcheck_${process.pid}_${crypto.randomBytes(3).toString('hex')}`);
      fs.writeFileSync(probe, 'ok', 'utf-8');
      fs.unlinkSync(probe);
      return { writable: true };
    } catch (err) {
      return {
        writable: false,
        reason: err instanceof Error ? err.message : 'Storage root is not writable.',
      };
    }
  }

  getDiagnostics(): StorageHealthDiagnostics {
    const health = this.verifyHealth();
    const hasCustomRoot = Boolean(process.env.WORKSPACE_STORAGE_ROOT?.trim());
    const isEphemeralServerless =
      Boolean(
        process.env.VERCEL ||
          process.env.VERCEL_ENV ||
          process.env.AWS_LAMBDA_FUNCTION_NAME ||
          process.env.FUNCTION_TARGET
      ) && !hasCustomRoot;
    const isEphemeralCloudRun =
      Boolean(process.env.K_SERVICE) &&
      process.env.WORKSPACE_VOLUME_DURABLE !== 'true' &&
      !hasCustomRoot;

    return {
      adapter: this.adapterName,
      writable: health.writable,
      durableWarning: isEphemeralServerless
        ? 'Running in a stateless serverless runtime using ephemeral /tmp workspace storage; workspace data persists only within a warm function instance. Export a Workspace Backup JSON to preserve or restore documents across cold starts.'
        : isEphemeralCloudRun
          ? 'Running on Cloud Run container overlay filesystem without a mounted persistent volume; workspace data survives process restarts within an instance but is reset on revision redeploys unless WORKSPACE_STORAGE_ROOT points to a persistent mount or workspace backups are exported.'
          : null,
    };
  }

  ensureDir(dirPath: string): void {
    fs.mkdirSync(dirPath, { recursive: true });
  }

  exists(targetPath: string): boolean {
    return fs.existsSync(targetPath);
  }

  readText(targetPath: string): string {
    return fs.readFileSync(targetPath, 'utf-8');
  }

  readBuffer(targetPath: string): Buffer {
    return fs.readFileSync(targetPath);
  }

  writeAtomic(targetPath: string, data: Uint8Array | string): void {
    atomicWriteFileSyncImpl(targetPath, data);
  }

  deleteFile(targetPath: string): void {
    if (fs.existsSync(targetPath)) {
      fs.unlinkSync(targetPath);
    }
  }

  removeDirRecursive(targetPath: string): void {
    if (fs.existsSync(targetPath)) {
      fs.rmSync(targetPath, { recursive: true, force: true });
    }
  }

  listEntries(dirPath: string): fs.Dirent[] {
    if (!fs.existsSync(dirPath)) return [];
    return fs.readdirSync(dirPath, { withFileTypes: true });
  }

  sha256(data: Uint8Array | string): string {
    return crypto.createHash('sha256').update(data).digest('hex');
  }
}
