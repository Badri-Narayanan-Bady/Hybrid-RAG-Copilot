import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import {
  atomicWriteFileSync,
  getSystemStorageDir,
  getWorkspaceAcl,
  saveWorkspaceAcl,
  sanitizeWorkspaceId,
  StorageUnavailableError,
  verifyStorageHealth,
  workspaceExists,
} from './workspaceStore.ts';

export type UserRole = 'admin' | 'member' | 'readonly';

export interface StoredUserRecord {
  userId: string;
  username: string;
  role: UserRole;
  passwordHash: string; // scrypt$salt$hash
  tokenVersion: number;
  createdAt: string;
}

export interface AuthSessionUser {
  userId: string;
  username: string;
  role: UserRole;
  tokenVersion: number;
  jti: string;
}

interface AuthStoreFile {
  users: StoredUserRecord[];
  revokedJtis: Array<{ jti: string; expiresAt: number }>;
}

// Ephemeral fallback key generated at process boot if AUTH_SESSION_SECRET is unset
const EPHEMERAL_RUNTIME_SECRET = crypto.randomBytes(32).toString('hex');

function getSessionSecret(): string {
  const configured = process.env.AUTH_SESSION_SECRET?.trim();
  if (configured) return configured;

  if (process.env.VERCEL || process.env.VERCEL_ENV) {
    const entropySeed = [
      process.env.VERCEL_PROJECT_ID || '',
      process.env.VERCEL_ORG_ID || '',
      process.env.VERCEL_DEPLOYMENT_ID || '',
      process.env.VERCEL_PROJECT_PRODUCTION_URL || process.env.VERCEL_URL || '',
      process.env.GEMINI_API_KEY || '',
      'hybrid-rag-copilot-vercel-cap-v1',
    ].join('|');
    return crypto.createHash('sha256').update(entropySeed).digest('hex');
  }

  return EPHEMERAL_RUNTIME_SECRET;
}

export function isAuthRequired(): boolean {
  return process.env.AUTH_REQUIRED === 'true';
}

function getAuthStorePath(): string {
  return path.join(getSystemStorageDir(), 'auth_users.json');
}

function loadAuthStore(): AuthStoreFile {
  const filePath = getAuthStorePath();
  if (!fs.existsSync(filePath)) {
    return { users: [], revokedJtis: [] };
  }
  try {
    const parsed = JSON.parse(fs.readFileSync(filePath, 'utf-8')) as Partial<AuthStoreFile>;
    const now = Date.now();
    return {
      users: Array.isArray(parsed.users) ? parsed.users : [],
      revokedJtis: Array.isArray(parsed.revokedJtis)
        ? parsed.revokedJtis.filter((r) => r.expiresAt > now)
        : [],
    };
  } catch {
    try {
      fs.renameSync(filePath, `${filePath}.corrupt.${Date.now()}`);
    } catch {
      // ignore quarantine error
    }
    return { users: [], revokedJtis: [] };
  }
}

function saveAuthStore(store: AuthStoreFile): void {
  const now = Date.now();
  const pruned: AuthStoreFile = {
    users: store.users,
    revokedJtis: store.revokedJtis.filter((r) => r.expiresAt > now).slice(-500),
  };
  atomicWriteFileSync(getAuthStorePath(), JSON.stringify(pruned, null, 2));
}

export function hashPasswordScrypt(password: string): string {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, salt, 64).toString('hex');
  return `scrypt$${salt}$${derived}`;
}

export function verifyPasswordScrypt(password: string, storedHash: string): boolean {
  const parts = storedHash.split('$');
  if (parts.length !== 3 || parts[0] !== 'scrypt') return false;
  const [, salt, hexHash] = parts;
  const expected = Buffer.from(hexHash, 'hex');
  const actual = crypto.scryptSync(password, salt, 64);
  if (expected.length !== actual.length) return false;
  return crypto.timingSafeEqual(expected, actual);
}

/**
 * Ensures any AUTH_ADMIN_PASSCODE configured in process.env is seeded as an
 * initial admin user if no admin exists yet (never uses hardcoded passcodes).
 */
export function ensureEnvSeededAdmin(): void {
  const envPass = process.env.AUTH_ADMIN_PASSCODE?.trim();
  if (!envPass) return;
  const store = loadAuthStore();
  if (store.users.some((u) => u.username === 'admin')) return;
  store.users.push({
    userId: 'usr_admin',
    username: 'admin',
    role: 'admin',
    passwordHash: hashPasswordScrypt(envPass),
    tokenVersion: 1,
    createdAt: new Date().toISOString(),
  });
  saveAuthStore(store);
}

export function registerOrSetupUser(params: {
  username: string;
  password: string;
  role?: UserRole;
  requireFirstRunOrAdmin?: AuthSessionUser | null;
}): { user: Omit<StoredUserRecord, 'passwordHash'>; token: string } {
  const username = params.username.trim().toLowerCase();
  if (!/^[a-z0-9._-]{3,40}$/.test(username)) {
    throw new Error('Username must be 3-40 alphanumeric characters (._- allowed).');
  }
  if (params.password.length < 8) {
    throw new Error('Password must be at least 8 characters long.');
  }

  ensureEnvSeededAdmin();
  const store = loadAuthStore();
  const isFirstUser = store.users.length === 0;

  if (store.users.some((u) => u.username === username)) {
    throw new Error('Username already exists.');
  }

  const assignedRole: UserRole = isFirstUser
    ? 'admin'
    : params.requireFirstRunOrAdmin?.role === 'admin' && params.role
      ? params.role
      : 'member';

  const user: StoredUserRecord = {
    userId: `usr_${crypto.randomBytes(6).toString('hex')}`,
    username,
    role: assignedRole,
    passwordHash: hashPasswordScrypt(params.password),
    tokenVersion: 1,
    createdAt: new Date().toISOString(),
  };

  store.users.push(user);
  saveAuthStore(store);

  const token = signSessionToken(user);
  const { passwordHash: _, ...publicUser } = user;
  return { user: publicUser, token };
}

export function authenticateUser(params: {
  username: string;
  password: string;
}): { user: Omit<StoredUserRecord, 'passwordHash'>; token: string } | null {
  ensureEnvSeededAdmin();
  const store = loadAuthStore();
  const target = store.users.find((u) => u.username === params.username.trim().toLowerCase());
  if (!target) return null;
  if (!verifyPasswordScrypt(params.password, target.passwordHash)) {
    return null;
  }
  const token = signSessionToken(target);
  const { passwordHash: _, ...publicUser } = target;
  return { user: publicUser, token };
}

export function signSessionToken(user: StoredUserRecord, ttlSeconds = 12 * 3600): string {
  const nowSec = Math.floor(Date.now() / 1000);
  const payload = {
    sub: user.userId,
    username: user.username,
    role: user.role,
    tv: user.tokenVersion,
    jti: crypto.randomBytes(10).toString('hex'),
    iat: nowSec,
    exp: nowSec + ttlSeconds,
  };
  const encodedPayload = Buffer.from(JSON.stringify(payload)).toString('base64url');
  const sig = crypto
    .createHmac('sha256', getSessionSecret())
    .update(`v1.${encodedPayload}`)
    .digest('base64url');
  return `v1.${encodedPayload}.${sig}`;
}

export function verifySessionToken(token: string | undefined | null): AuthSessionUser | null {
  if (!token || !token.startsWith('v1.')) return null;
  const parts = token.split('.');
  if (parts.length !== 3) return null;
  const [, encodedPayload, providedSig] = parts;

  const expectedSig = crypto
    .createHmac('sha256', getSessionSecret())
    .update(`v1.${encodedPayload}`)
    .digest('base64url');

  const a = Buffer.from(providedSig);
  const b = Buffer.from(expectedSig);
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) {
    return null;
  }

  try {
    const payload = JSON.parse(Buffer.from(encodedPayload, 'base64url').toString('utf-8')) as {
      sub: string;
      username: string;
      role: UserRole;
      tv: number;
      jti: string;
      exp: number;
    };
    if (!payload.exp || payload.exp * 1000 <= Date.now()) {
      return null;
    }

    const store = loadAuthStore();
    if (store.revokedJtis.some((r) => r.jti === payload.jti)) {
      return null;
    }
    const dbUser = store.users.find((u) => u.userId === payload.sub);
    if (!dbUser || dbUser.tokenVersion !== payload.tv) {
      return null;
    }

    return {
      userId: dbUser.userId,
      username: dbUser.username,
      role: dbUser.role,
      tokenVersion: dbUser.tokenVersion,
      jti: payload.jti,
    };
  } catch {
    return null;
  }
}

export function revokeSessionToken(token: string): boolean {
  const user = verifySessionToken(token);
  if (!user) return false;
  const store = loadAuthStore();
  store.revokedJtis.push({
    jti: user.jti,
    expiresAt: Date.now() + 24 * 3600 * 1000,
  });
  saveAuthStore(store);
  return true;
}

export function rotateUserTokens(userId: string): string | null {
  const store = loadAuthStore();
  const user = store.users.find((u) => u.userId === userId);
  if (!user) return null;
  user.tokenVersion += 1;
  saveAuthStore(store);
  return signSessionToken(user);
}

export function getAuthStatusSummary() {
  ensureEnvSeededAdmin();
  const store = loadAuthStore();
  return {
    authRequired: isAuthRequired(),
    hasUsers: store.users.length > 0,
    userCount: store.users.length,
  };
}

/**
 * Capability token binding an unauthenticated browser workspace session
 * to its workspaceId when AUTH_REQUIRED is false, preventing cross-workspace
 * IDOR access if a workspace has enabled/issued capability or user ownership.
 */
export function signWorkspaceCapabilityToken(workspaceId: string): string {
  const safeId = sanitizeWorkspaceId(workspaceId);
  const sig = crypto
    .createHmac('sha256', getSessionSecret())
    .update(`ws-cap:${safeId}`)
    .digest('base64url');
  return `wsc.${safeId}.${sig}`;
}

export function verifyWorkspaceCapabilityToken(
  token: string | undefined | null,
  workspaceId: string
): boolean {
  if (!token || !token.startsWith('wsc.')) return false;
  const expected = signWorkspaceCapabilityToken(workspaceId);
  const a = Buffer.from(token);
  const b = Buffer.from(expected);
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

export function authorizeWorkspaceRequest(params: {
  workspaceId: string;
  authUser: AuthSessionUser | null;
  workspaceCapToken?: string | null;
  action: 'read' | 'write' | 'delete' | 'admin';
}): { allowed: boolean; statusCode: 200 | 401 | 403 | 503; reason?: string } {
  const safeId = sanitizeWorkspaceId(params.workspaceId);

  if (isAuthRequired() && !params.authUser) {
    return {
      allowed: false,
      statusCode: 401,
      reason: 'Authentication required. Sign in to obtain a valid session token.',
    };
  }

  let existed = false;
  let acl: ReturnType<typeof getWorkspaceAcl>;
  try {
    const storageHealth = verifyStorageHealth();
    if (!storageHealth.writable) {
      return {
        allowed: false,
        statusCode: 503,
        reason: `Persistent workspace storage is currently unavailable (${storageHealth.reason || 'unwritable'}).`,
      };
    }
    existed = workspaceExists(safeId);
    acl = getWorkspaceAcl(safeId, false);
  } catch (err) {
    if (err instanceof StorageUnavailableError) {
      return {
        allowed: false,
        statusCode: 503,
        reason: err.message,
      };
    }
    return {
      allowed: false,
      statusCode: 503,
      reason: err instanceof Error ? err.message : 'Workspace storage is temporarily unavailable.',
    };
  }

  if (params.authUser) {
    if (params.authUser.role === 'readonly' && params.action !== 'read') {
      return {
        allowed: false,
        statusCode: 403,
        reason: 'Read-only role cannot modify workspace documents or settings.',
      };
    }

    // Claim ownership on newly created unclaimed workspaces
    if (!acl.ownerUserId && (!existed || params.action !== 'read' || safeId !== 'default_workspace')) {
      saveWorkspaceAcl({
        ...acl,
        ownerUserId: params.authUser.userId,
        members: { ...acl.members, [params.authUser.userId]: 'owner' },
      });
      return { allowed: true, statusCode: 200 };
    }

    if (acl.ownerUserId) {
      if (
        acl.ownerUserId === params.authUser.userId ||
        params.authUser.role === 'admin' ||
        acl.visibility === 'shared'
      ) {
        return { allowed: true, statusCode: 200 };
      }
      const memberRole = acl.members[params.authUser.userId];
      if (memberRole && (memberRole !== 'readonly' || params.action === 'read')) {
        return { allowed: true, statusCode: 200 };
      }
      return {
        allowed: false,
        statusCode: 403,
        reason: `Access denied: workspace "${safeId}" belongs to another user.`,
      };
    }
    return { allowed: true, statusCode: 200 };
  }

  // AUTH_REQUIRED=false anonymous mode:
  // Any workspace owned by a registered user cannot be accessed anonymously!
  if (acl.ownerUserId) {
    return {
      allowed: false,
      statusCode: 401,
      reason: `Workspace "${safeId}" is private and requires user authentication.`,
    };
  }

  // If a workspace capability token is provided, validate it strictly against workspaceId
  if (params.workspaceCapToken && !verifyWorkspaceCapabilityToken(params.workspaceCapToken, safeId)) {
    return {
      allowed: false,
      statusCode: 403,
      reason: `Invalid workspace capability token for "${safeId}".`,
    };
  }

  return { allowed: true, statusCode: 200 };
}
