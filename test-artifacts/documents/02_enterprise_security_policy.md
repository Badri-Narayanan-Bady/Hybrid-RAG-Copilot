# Enterprise Information Security Policy Manual

Effective Date: January 1, 2026
Policy Owner: Office of the Chief Information Security Officer (CISO)

## 1. Access Control and Authentication

### 1.1 Multi-Factor Authentication (MFA)
All workforce accounts must enforce phishing-resistant MFA. Privileged administrator roles must authenticate exclusively using hardware FIDO2 WebAuthn security keys; SMS and voice one-time codes are strictly prohibited.

### 1.2 Role-Based Access Control (RBAC)
Permissions are assigned according to least-privilege RBAC tiers:

| Role Tier | Knowledge Upload | Query & Citation Access | Settings & Reindex | Audit Export |
|---|---|---|---|---|
| Viewer | No | Yes | No | No |
| Operator | Yes | Yes | No | No |
| Auditor | No | Yes | No | Yes |
| Administrator | Yes | Yes | Yes | Yes |

### 1.3 Session Expiration Policy
Under the baseline January 1, 2026 security schedule, inactive standard SSO user sessions expire after 20 minutes of inactivity. Privileged administrator console sessions expire after 10 minutes of inactivity.

## 2. Cryptographic Standards and Data Retention

### 2.1 Data Encryption Requirements
- Data at rest in workspace storage volumes must use AES-256-GCM authenticated encryption.
- All client-server and inter-service network transport must enforce TLS 1.3 with perfect forward secrecy.

### 2.2 Retention and Audit Logging
Operational application logs are retained in searchable hot storage for 90 days. Tamper-evident security audit logs are archived in WORM immutable storage for 7 years to satisfy regulatory compliance.
