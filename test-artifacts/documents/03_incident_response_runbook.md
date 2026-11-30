# Production Incident Response Runbook

## 1. Protocol & SDK Fault Reference

### 1.1 C++ SDK HTTP/2 Connection Error E-4021
Error `E-4021` occurs in the `C++` client `SDK` when an upstream TLS reverse proxy negotiates `HTTP/1.1` instead of `HTTP/2` (ALPN `h2`) on gRPC telemetry streams, or when client certificates lack the `extendedKeyUsage=clientAuth` extension.

### 1.2 Gateway Authentication Timeout AUTH_TIMEOUT
`AUTH_TIMEOUT` triggers when the identity broker token introspection call exceeds 2500 ms across 3 consecutive retries. Wireless diagnostic telemetry nodes operating on `802.11ax` must maintain RSSI above -67 dBm to prevent packet retransmission stalls.

## 2. Six-Step Escalation and Remediation Workflow
1. Acknowledge the PagerDuty alert within 5 minutes and open incident channel `#inc-triage`.
2. Capture ingress proxy logs and filter for `E-4021` or `AUTH_TIMEOUT` correlation IDs.
3. Verify ALPN `h2` negotiation on port 8443 using `openssl s_client -alpn h2`.
4. Drain degraded edge replicas from the load balancer if error rate exceeds 2.5%.
5. Apply hotfix configuration or roll back to the previous verified container digest.
6. Publish the blameless post-incident review within 48 hours of service restoration.
