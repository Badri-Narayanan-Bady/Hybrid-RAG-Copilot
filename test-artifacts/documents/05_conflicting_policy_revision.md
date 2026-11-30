# Security Policy Revision Addendum — Mid-Year Update

Effective Date: July 1, 2026
Supersedes: Section 1.3 of Enterprise Information Security Policy Manual (January 1, 2026)

## 1. Revised Session Expiration Mandate
Effective July 1, 2026, all inactive standard SSO user sessions must expire after 15 minutes of inactivity (tightened from the previous 20-minute limit established on January 1, 2026).

Privileged administrator console sessions must expire after 5 minutes of inactivity (reduced from 10 minutes).

## 2. Enforcement Mechanism
Identity gateways must enforce the 15-minute idle timeout server-side regardless of client keep-alive heartbeats.
