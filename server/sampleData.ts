import { PDFDocument, StandardFonts, rgb } from 'pdf-lib';
import type { EvaluationQuestion } from '../src/rag/types.ts';

export const SAMPLE_NETWORK_MANUAL_MD = `# HelixNet NX-9000 Enterprise Gateway Installation Manual

## 1. Hardware Prerequisites & Environmental Specifications

The HelixNet NX-9000 Edge Gateway is designed for campus aggregation and high-throughput branch routing. Before rack installation, verify that the equipment room meets all environmental and electrical prerequisites.

- Minimum rack depth: 750 mm (29.5 inches) four-post EIA-310-D cabinet.
- Operating ambient temperature: 0°C to 45°C (32°F to 113°F) with front-to-back airflow clearance of at least 150 mm.
- Primary power supply: Dual-redundant 100-240 VAC, 50/60 Hz, 650 W hot-swappable PSU modules (Part No. HN-PSU-650R).
- Chassis grounding: Connect a 6 AWG copper grounding conductor to the rear M6 dual-lug ground terminal; earth resistance must not exceed 1.5 ohms.

## 2. Network Interface & Port Allocation Matrix

Control-plane and telemetry services bind to dedicated TCP and UDP ports. Firewall rules on upstream security appliances must permit only the required administrative and protocol ports listed below.

| Service Name | Transport Protocol | Default Port | Encryption Standard | Notes |
|---|---|---|---|---|
| Management HTTPS / REST API | TCP | 8443 | TLS 1.3 (HTTP/2) | Mutual TLS required in production |
| Telemetry gRPC Stream | TCP | 9443 | TLS 1.3 + ALPN h2 | Emits metrics every 15 seconds |
| 802.11ax CAPWAP Control | UDP | 5246 | DTLS 1.2 | Wireless controller tunnel |
| 802.11ax CAPWAP Data | UDP | 5247 | AES-256-GCM | Encrypted AP data plane |
| NTP Time Sync | UDP | 123 | NTS (RFC 8915) | Required for certificate validation |
| Syslog Audit Forwarder | TCP | 6514 | TLS 1.3 | RFC 5425 structured audit logs |

Note that legacy HTTP/1.1 plaintext traffic on port 8080 is disabled by default starting in firmware release v4.2.0. Administrators migrating from v3.x must update automation scripts to negotiate HTTP/2 over port 8443.

## 3. Wireless Controller & 802.11ax Radio Commissioning

To enable Wi-Fi 6 (802.11ax) access points managed by the NX-9000 controller:

1. Verify that management VLAN 120 is trunked on uplink interfaces \`eth0\` and \`eth1\` with MTU set to 9000 bytes for jumbo CAPWAP frames.
2. Enable Target Wake Time (TWT) and OFDMA scheduling inside the radio profile \`corp-80211ax-highdensity\`.
3. Set 5 GHz channel width to 40 MHz in dense office environments (do not use 160 MHz channels in multi-floor deployments due to co-channel interference).
4. Configure minimum basic data rate to 12 Mbps on 5 GHz radios and 24 Mbps on 6 GHz radios to limit excessive management frame airtime.

## 4. C++ Telemetry SDK Integration & Error Diagnostics

Third-party monitoring agents written with the HelixNet C++ Telemetry SDK (libhelixcpp v2.4.1) connect to the gateway gRPC endpoint on TCP port 9443 using HTTP/2 multiplexing.

### 4.1 Common C++ SDK Error Codes

- **E-4021 (TLS_HANDSHAKE_ALPN_MISMATCH)**: Returned when the client C++ runtime uses OpenSSL older than 1.1.1k without ALPN \`h2\` advertisement. Upgrade to OpenSSL 3.0+ and explicitly call \`ChannelConfig::SetAlpnProtocol("h2")\`.
- **E-4088 (TOKEN_BUCKET_EXHAUSTED)**: Returned when telemetry polling exceeds 250 requests per second per client certificate CN. Implement exponential backoff starting at 250 ms with full jitter.
- **E-5104 (RING_BUFFER_OVERRUN)**: Indicates the local C++ consumer thread failed to drain shared memory frames within 40 ms. Increase \`HN_RX_RING_SLOTS\` from 1024 to 4096 in \`helix_sdk.conf\`.

## 5. High Availability Failover & Backup Recovery

Active-Standby HA clusters synchronize state tables over dedicated heartbeat link \`ha0\` at 10 Gbps. Failover convergence time must remain under 850 milliseconds for stateful TCP sessions.

Before performing firmware upgrades:

1. Export an encrypted configuration archive using \`helixctl backup --encrypt --cipher aes-256-gcm --out /var/backups/nx9000.hbk\`.
2. Store the offline recovery passphrase in the enterprise hardware vault.
3. Upgrade the standby node first, verify heartbeat quorum status is \`SYNCED\`, then issue \`helixctl ha switchover --graceful\`.
`;

export const SAMPLE_SECURITY_POLICY_MD = `# Meridian Enterprise Information Security & Compliance Policy

## 1. Scope & Governance

This policy governs all employees, contractors, and automated service accounts accessing Meridian production infrastructure, internal code repositories, and customer data stores. Policy compliance is audited quarterly by the Information Security Risk Committee.

## 2. Data Classification Tiers

All organizational records must be tagged under one of four mandatory classification tiers:

| Classification Tier | Examples | Storage Encryption | External Sharing |
|---|---|---|---|
| Public | Marketing brochures, public docs | TLS in transit | Permitted |
| Internal | Org charts, SOPs, sprint plans | AES-256 at rest | Employees only |
| Confidential | Financial forecasts, source code | AES-256 + KMS CMK | NDA + VP approval |
| Restricted | Customer PII, payment tokens, keys | AES-256-GCM + HSM | Strictly prohibited |

## 3. Authentication, Passwords & Key Rotation

### 3.1 Human User Authentication

- Phishing-resistant FIDO2 hardware security keys (WebAuthn) are mandatory for all production infrastructure, cloud console, and VPN access.
- SMS-based one-time passcodes (OTP) are prohibited for administrative accounts.
- Interactive administrative sessions automatically lock after 15 minutes of inactivity and expire completely after 8 hours.

### 3.2 Cryptographic Key & Secret Rotation

- Production TLS leaf certificates must have a maximum validity of 90 days and renew automatically via ACME at 60 days.
- Service account API tokens and database credentials must rotate every 45 days.
- Hardware Security Module (HSM) master key-encrypting keys (KEKs) must undergo annual ceremonial rotation. Note: Legacy Section 3.2 archival appendices from 2023 referenced a 90-day API token rotation cycle, which was superseded by the stricter 45-day requirement effective Q1 2025.

## 4. Incident Response & SLA Escalation Matrix

Security incidents are triaged into Severity 1 (Critical), Severity 2 (High), and Severity 3 (Moderate).

- **Severity 1 (Critical)**: Confirmed unauthorized access to Restricted data or active production ransomware. Initial Security Operations Center (SOC) acknowledgment SLA is **15 minutes**, executive notification within **60 minutes**, and containment isolation within **2 hours**.
- **Severity 2 (High)**: Suspected credential compromise without confirmed exfiltration, or critical vulnerability with active public exploit. Acknowledgment SLA is **1 hour**, remediation plan within **12 hours**.
- **Severity 3 (Moderate)**: Isolated malware alert on a non-production workstation or minor policy drift. Acknowledgment SLA is **4 business hours**.

## 5. Audit Logging & Retention Requirements

All authentication events, privilege escalations, firewall drops, and Restricted-tier data reads must be streamed in real time to the immutable WORM (Write-Once-Read-Many) SIEM cluster over TLS 1.3 (port 6514).

- Security & authentication audit logs must be retained online for **365 days** and archived in cold immutable storage for **7 years (2,555 days)**.
- Log deletion or retention-policy modification requires dual-custody approval from both the Chief Information Security Officer (CISO) and Legal Counsel.

## 6. Third-Party Vendor & Contractor Access

Contractors requiring temporary access to Internal or Confidential environments must:

1. Complete annual security awareness training prior to account provisioning.
2. Connect exclusively through zero-trust identity-aware proxy tunnels (no persistent split-tunnel VPNs).
3. Have time-bound access grants automatically expire after a maximum of **30 days** unless explicitly renewed by the sponsoring Engineering Director.
`;

export async function generateSampleCommissioningPdf(): Promise<Uint8Array> {
  const pdfDoc = await PDFDocument.create();
  const fixedDate = new Date('2026-01-15T00:00:00.000Z');
  pdfDoc.setTitle('Equipment Commissioning & Pressure Safety Guide');
  pdfDoc.setAuthor('Meridian Industrial Operations');
  pdfDoc.setCreationDate(fixedDate);
  pdfDoc.setModificationDate(fixedDate);

  const fontRegular = await pdfDoc.embedFont(StandardFonts.Helvetica);
  const fontBold = await pdfDoc.embedFont(StandardFonts.HelveticaBold);

  const pagesContent: Array<{
    heading: string;
    paragraphs: string[];
    table?: string[][];
  }> = [
    {
      heading: '1. Pre-Commissioning Inspection Overview',
      paragraphs: [
        'All industrial cooling and pressure-manifold units (Model Series HX-400) must pass a documented pre-commissioning inspection before initial energization.',
        'The commissioning lead must verify mechanical torque markings on flange bolts, inspect electrical insulation resistance, and confirm emergency stop (E-Stop) circuit continuity.',
        'Never bypass safety interlocks during initial test runs. Any unit failing mechanical or electrical pre-checks must be tagged Out of Service immediately.',
      ],
    },
    {
      heading: '2. Pressure & Electrical Tolerance Limits',
      paragraphs: [
        'During static hydro-testing and cold-loop pressurization, operating values must remain strictly within the certified tolerance envelope specified in Table 2.1.',
        'If manifold differential pressure exceeds 4.8 bar during ramp-up, the automatic relief valve RV-12 opens to vent excess nitrogen into the containment header.',
      ],
      table: [
        ['Parameter', 'Nominal Value', 'Allowed Tolerance', 'Trip Threshold'],
        ['Supply Voltage', '480 VAC 3-Phase', '+/- 5% (456-504 V)', '515 VAC'],
        ['Insulation Resistance', '500 MOhm min', '>= 250 MOhm', '< 100 MOhm'],
        ['Primary Loop Pressure', '3.5 bar', '3.1 - 3.9 bar', '4.8 bar'],
        ['Coolant Flow Rate', '140 L/min', '128 - 155 L/min', '< 110 L/min'],
      ],
    },
    {
      heading: '3. Electrical Grounding & Lockout-Tagout (LOTO)',
      paragraphs: [
        'Before opening the main 480 VAC breaker cabinet, technicians must execute full Lockout-Tagout (LOTO) verification using a CAT IV 600V rated multimeter.',
        'Perform the Live-Dead-Live test sequence on all three phase conductors (L1, L2, L3) and confirm zero potential relative to chassis ground.',
        'Equipment bonding straps must exhibit DC resistance below 0.1 ohms between the skid frame and the facility equipotential grounding grid.',
      ],
    },
    {
      heading: '4. Step-by-Step Commissioning Sequence',
      paragraphs: [
        'Step 1: Verify cooling loop reservoir fluid level is between the MIN and MAX sight-glass markers at 20 degrees Celsius ambient temperature.',
        'Step 2: Bleed trapped air from high-point manual vent valves V-04 and V-05 until steady laminar liquid flow appears without bubbles.',
        'Step 3: Energize control electronics (24 VDC bus) first and confirm PLC firmware checksum matches v7.3.2-certified in the diagnostics terminal.',
        'Step 4: Run circulation pump at 35% VFD speed for 20 minutes while logging bearing vibration below 2.2 mm/s RMS.',
      ],
    },
    {
      heading: '5. Emergency Shutdown & Depressurization Procedure',
      paragraphs: [
        'In the event of coolant leak detection, smoke sensor trip, or primary loop pressure exceeding 4.8 bar, press the red mushroom E-Stop actuator immediately.',
        'Do not attempt to loosen manifold inspection ports until loop pressure gauges read 0.0 bar and fluid temperature drops below 35 degrees Celsius.',
        'Wait at least 15 minutes after main breaker disconnect for VFD DC-bus capacitors to discharge below 50 VDC before servicing inverter modules.',
      ],
    },
    {
      heading: '6. Sign-Off & Calibration Certificate Archival',
      paragraphs: [
        'Completed commissioning checklists, pressure sensor calibration certificates, and thermal camera baselines must be signed by both the Field Engineer and Site Safety Officer.',
        'Upload signed commissioning packets to the Maintenance Management Repository within 24 hours of handover. Calibration intervals for pressure transducers PT-01 and PT-02 are set to 12 months.',
      ],
    },
  ];

  for (let idx = 0; idx < pagesContent.length; idx++) {
    const spec = pagesContent[idx];
    const page = pdfDoc.addPage([612, 792]);
    let y = 740;

    page.drawText('MERIDIAN INDUSTRIAL OPERATIONS — EQUIPMENT COMMISSIONING GUIDE', {
      x: 50,
      y,
      size: 9,
      font: fontBold,
      color: rgb(0.35, 0.4, 0.48),
    });
    y -= 28;

    page.drawText(spec.heading, {
      x: 50,
      y,
      size: 15,
      font: fontBold,
      color: rgb(0.06, 0.09, 0.16),
    });
    y -= 24;

    for (const para of spec.paragraphs) {
      const words = para.split(' ');
      let line = '';
      for (const word of words) {
        const testLine = line ? `${line} ${word}` : word;
        if (fontRegular.widthOfTextAtSize(testLine, 11) > 512) {
          page.drawText(line, { x: 50, y, size: 11, font: fontRegular, color: rgb(0.12, 0.16, 0.23) });
          y -= 16;
          line = word;
        } else {
          line = testLine;
        }
      }
      if (line) {
        page.drawText(line, { x: 50, y, size: 11, font: fontRegular, color: rgb(0.12, 0.16, 0.23) });
        y -= 24;
      }
    }

    if (spec.table) {
      y -= 6;
      const colWidths = [145, 115, 140, 110];
      for (let r = 0; r < spec.table.length; r++) {
        const row = spec.table[r];
        let x = 50;
        const rowFont = r === 0 ? fontBold : fontRegular;
        for (let c = 0; c < row.length; c++) {
          page.drawText(row[c], {
            x,
            y,
            size: 10,
            font: rowFont,
            color: rgb(0.08, 0.12, 0.2),
          });
          x += colWidths[c];
        }
        y -= 18;
      }
    }

    page.drawText(`Page ${idx + 1} of ${pagesContent.length}`, {
      x: 50,
      y: 40,
      size: 9,
      font: fontRegular,
      color: rgb(0.45, 0.5, 0.58),
    });
  }

  return await pdfDoc.save();
}

export const SAMPLE_EVALUATION_DATASET: EvaluationQuestion[] = [
  {
    id: 'Q01',
    question: 'What is the maximum allowed chassis grounding earth resistance for the HelixNet NX-9000?',
    category: 'numerical_table',
    referenceAnswer: 'Earth resistance must not exceed 1.5 ohms using a 6 AWG copper grounding conductor.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'earth resistance must not exceed 1.5 ohms',
      },
    ],
  },
  {
    id: 'Q02',
    question: 'Which TCP port and protocol does the Management HTTPS REST API use on the NX-9000?',
    category: 'technical_identifier',
    referenceAnswer: 'Management HTTPS / REST API binds to TCP port 8443 using TLS 1.3 (HTTP/2).',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'Management HTTPS / REST API',
      },
    ],
  },
  {
    id: 'Q03',
    question: 'Why does C++ SDK error E-4021 occur and how do you fix it?',
    category: 'technical_identifier',
    referenceAnswer: 'E-4021 (TLS_HANDSHAKE_ALPN_MISMATCH) occurs when the C++ runtime uses OpenSSL older than 1.1.1k without ALPN h2 advertisement; upgrade to OpenSSL 3.0+ and call ChannelConfig::SetAlpnProtocol("h2").',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'E-4021 (TLS_HANDSHAKE_ALPN_MISMATCH)',
      },
    ],
  },
  {
    id: 'Q04',
    question: 'What backoff strategy is recommended when hitting C++ SDK error E-4088?',
    category: 'technical_identifier',
    referenceAnswer: 'Implement exponential backoff starting at 250 ms with full jitter when polling exceeds 250 requests per second.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'E-4088 (TOKEN_BUCKET_EXHAUSTED)',
      },
    ],
  },
  {
    id: 'Q05',
    question: 'What configuration change resolves RING_BUFFER_OVERRUN E-5104?',
    category: 'technical_identifier',
    referenceAnswer: 'Increase HN_RX_RING_SLOTS from 1024 to 4096 in helix_sdk.conf.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'E-5104 (RING_BUFFER_OVERRUN)',
      },
    ],
  },
  {
    id: 'Q06',
    question: 'What channel width should be configured on 5 GHz 802.11ax radios in dense office deployments?',
    category: 'direct',
    referenceAnswer: 'Set 5 GHz channel width to 40 MHz in dense office environments and avoid 160 MHz due to co-channel interference.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'Set 5 GHz channel width to 40 MHz',
      },
    ],
  },
  {
    id: 'Q07',
    question: 'What is the maximum failover convergence time for an Active-Standby NX-9000 HA cluster?',
    category: 'numerical_table',
    referenceAnswer: 'Failover convergence time must remain under 850 milliseconds for stateful TCP sessions.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'under 850 milliseconds',
      },
    ],
  },
  {
    id: 'Q08',
    question: 'Which UDP ports are used by 802.11ax CAPWAP control and data tunnels?',
    category: 'numerical_table',
    referenceAnswer: 'UDP 5246 (DTLS 1.2) for CAPWAP Control and UDP 5247 (AES-256-GCM) for CAPWAP Data.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: '802.11ax CAPWAP Control',
      },
    ],
  },
  {
    id: 'Q09',
    question: 'Why was plaintext HTTP/1.1 on port 8080 disabled in NX-9000 firmware v4.2.0?',
    category: 'semantic',
    referenceAnswer: 'Plaintext HTTP/1.1 on port 8080 is disabled by default in v4.2.0; automation scripts migrating from v3.x must negotiate HTTP/2 over TLS 1.3 on port 8443.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'HTTP/1.1 plaintext traffic on port 8080',
      },
    ],
  },
  {
    id: 'Q10',
    question: 'What encryption and key management is required for Confidential vs Restricted data tiers?',
    category: 'numerical_table',
    referenceAnswer: 'Confidential requires AES-256 + KMS CMK; Restricted requires AES-256-GCM + HSM and external sharing is strictly prohibited.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'corporate_security_policy_manual.md',
        anchorSubstring: 'Confidential | Financial forecasts',
      },
    ],
  },
  {
    id: 'Q11',
    question: 'Are SMS one-time passcodes allowed for administrative logins?',
    category: 'direct',
    referenceAnswer: 'No, SMS-based OTPs are prohibited for administrative accounts; phishing-resistant FIDO2 hardware keys are mandatory.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'corporate_security_policy_manual.md',
        anchorSubstring: 'SMS-based one-time passcodes',
      },
    ],
  },
  {
    id: 'Q12',
    question: 'How often must service account API tokens rotate under current policy versus the older 2023 appendix?',
    category: 'conflicting_passages',
    referenceAnswer: 'Current policy requires rotating service account API tokens every 45 days, superseding the legacy 2023 appendix that referenced a 90-day cycle.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'corporate_security_policy_manual.md',
        anchorSubstring: 'rotate every 45 days',
      },
    ],
  },
  {
    id: 'Q13',
    question: 'What are the SOC acknowledgment and containment SLAs for a Severity 1 Critical incident?',
    category: 'numerical_table',
    referenceAnswer: 'SOC acknowledgment SLA is 15 minutes, executive notification within 60 minutes, and containment isolation within 2 hours.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'corporate_security_policy_manual.md',
        anchorSubstring: 'Severity 1 (Critical)',
      },
    ],
  },
  {
    id: 'Q14',
    question: 'How long must security audit logs be retained online and in cold archival storage?',
    category: 'numerical_table',
    referenceAnswer: 'Retained online for 365 days and archived in cold immutable storage for 7 years (2,555 days).',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'corporate_security_policy_manual.md',
        anchorSubstring: '365 days',
      },
    ],
  },
  {
    id: 'Q15',
    question: 'Who must approve deletion or modification of audit log retention policies?',
    category: 'direct',
    referenceAnswer: 'Dual-custody approval from both the Chief Information Security Officer (CISO) and Legal Counsel.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'corporate_security_policy_manual.md',
        anchorSubstring: 'Chief Information Security Officer (CISO) and Legal Counsel',
      },
    ],
  },
  {
    id: 'Q16',
    question: 'What is the maximum automatic expiration duration for third-party contractor access grants?',
    category: 'direct',
    referenceAnswer: 'Time-bound contractor access grants automatically expire after a maximum of 30 days unless renewed.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'corporate_security_policy_manual.md',
        anchorSubstring: 'maximum of **30 days**',
      },
    ],
  },
  {
    id: 'Q17',
    question: 'At what pressure does relief valve RV-12 open on the HX-400 cooling manifold unit?',
    category: 'numerical_table',
    referenceAnswer: 'Relief valve RV-12 opens when manifold differential pressure exceeds 4.8 bar.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'equipment_commissioning_guide.pdf',
        anchorSubstring: '4.8 bar',
      },
    ],
  },
  {
    id: 'Q18',
    question: 'What is the minimum allowed electrical insulation resistance and trip threshold on HX-400?',
    category: 'numerical_table',
    referenceAnswer: 'Minimum allowed insulation resistance is >= 250 MOhm (nominal 500 MOhm min), with trip threshold < 100 MOhm.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'equipment_commissioning_guide.pdf',
        anchorSubstring: 'Insulation Resistance',
      },
    ],
  },
  {
    id: 'Q19',
    question: 'Which multimeter safety rating and test sequence are required before opening the 480 VAC breaker cabinet?',
    category: 'direct',
    referenceAnswer: 'Use a CAT IV 600V rated multimeter and perform the Live-Dead-Live test sequence on L1, L2, and L3.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'equipment_commissioning_guide.pdf',
        anchorSubstring: 'CAT IV 600V',
      },
    ],
  },
  {
    id: 'Q20',
    question: 'What circulation pump VFD speed and bearing vibration limit apply during Step 4 commissioning?',
    category: 'direct',
    referenceAnswer: 'Run the circulation pump at 35% VFD speed for 20 minutes while keeping bearing vibration below 2.2 mm/s RMS.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'equipment_commissioning_guide.pdf',
        anchorSubstring: '35% VFD speed',
      },
    ],
  },
  {
    id: 'Q21',
    question: 'How long must technicians wait after main breaker disconnect before servicing VFD inverter modules?',
    category: 'direct',
    referenceAnswer: 'Wait at least 15 minutes for VFD DC-bus capacitors to discharge below 50 VDC.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'equipment_commissioning_guide.pdf',
        anchorSubstring: '15 minutes',
      },
    ],
  },
  {
    id: 'Q22',
    question: 'Across both network and security manuals, which TCP port and encryption standard are used for immutable audit log forwarding?',
    category: 'multi_section',
    referenceAnswer: 'Syslog audit events stream to the immutable SIEM cluster over TCP port 6514 using TLS 1.3.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'Syslog Audit Forwarder',
      },
      {
        documentName: 'corporate_security_policy_manual.md',
        anchorSubstring: 'port 6514',
      },
    ],
  },
  {
    id: 'Q23',
    question: 'How do commissioning sign-offs and pressure transducer calibration intervals get documented?',
    category: 'semantic',
    referenceAnswer: 'Both Field Engineer and Site Safety Officer sign checklists and upload packets within 24 hours; PT-01 and PT-02 calibration interval is 12 months.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'equipment_commissioning_guide.pdf',
        anchorSubstring: 'PT-01 and PT-02',
      },
    ],
  },
  {
    id: 'Q24',
    question: 'What is the annual budget cap for Meridian employee home-office ergonomic stipends?',
    category: 'insufficient_evidence',
    referenceAnswer: 'Insufficient evidence: employee stipend amounts are not covered in the indexed technical or security documents.',
    expectedAbstention: true,
    groundTruthAnchors: [],
  },
  {
    id: 'Q25',
    question: 'Which Kubernetes Helm chart version is required to deploy the HelixNet billing microservice?',
    category: 'insufficient_evidence',
    referenceAnswer: 'Insufficient evidence: Kubernetes Helm charts and billing microservices are not documented in the indexed manuals.',
    expectedAbstention: true,
    groundTruthAnchors: [],
  },
  {
    id: 'Q26',
    question: 'What is the part number and wattage of the NX-9000 hot-swappable redundant power supply module?',
    category: 'technical_identifier',
    referenceAnswer: 'Dual-redundant 100-240 VAC, 50/60 Hz, 650 W hot-swappable PSU modules, Part No. HN-PSU-650R.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'HN-PSU-650R',
      },
    ],
  },
  {
    id: 'Q27',
    question: 'What minimum rack depth and airflow clearance are required for the NX-9000 chassis?',
    category: 'numerical_table',
    referenceAnswer: 'Minimum rack depth is 750 mm (29.5 inches) with at least 150 mm front-to-back airflow clearance.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: '750 mm',
      },
    ],
  },
  {
    id: 'Q28',
    question: 'Which wireless radio profile and MTU size must be configured for 802.11ax CAPWAP frames?',
    category: 'technical_identifier',
    referenceAnswer: 'Enable TWT and OFDMA inside radio profile corp-80211ax-highdensity, with VLAN 120 and MTU set to 9000 bytes on eth0 and eth1.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'corp-80211ax-highdensity',
      },
    ],
  },
  {
    id: 'Q29',
    question: 'What minimum basic data rates are recommended on 5 GHz and 6 GHz wireless radios?',
    category: 'numerical_table',
    referenceAnswer: '12 Mbps on 5 GHz radios and 24 Mbps on 6 GHz radios.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: '12 Mbps on 5 GHz',
      },
    ],
  },
  {
    id: 'Q30',
    question: 'What CLI command exports an encrypted NX-9000 backup archive prior to firmware upgrades?',
    category: 'technical_identifier',
    referenceAnswer: 'helixctl backup --encrypt --cipher aes-256-gcm --out /var/backups/nx9000.hbk.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'helixctl backup --encrypt',
      },
    ],
  },
  {
    id: 'Q31',
    question: 'Which NX-9000 cluster node should be upgraded first during high-availability maintenance?',
    category: 'direct',
    referenceAnswer: 'Upgrade the standby node first, verify heartbeat quorum status is SYNCED, then issue helixctl ha switchover --graceful.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'Upgrade the standby node first',
      },
    ],
  },
  {
    id: 'Q32',
    question: 'When do interactive administrative sessions lock for inactivity and expire completely?',
    category: 'numerical_table',
    referenceAnswer: 'Interactive administrative sessions lock after 15 minutes of inactivity and expire completely after 8 hours.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'corporate_security_policy_manual.md',
        anchorSubstring: '15 minutes of inactivity',
      },
    ],
  },
  {
    id: 'Q33',
    question: 'What is the maximum validity and ACME renewal window for production TLS leaf certificates?',
    category: 'numerical_table',
    referenceAnswer: 'Maximum validity of 90 days with automatic ACME renewal at 60 days.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'corporate_security_policy_manual.md',
        anchorSubstring: 'maximum validity of 90 days',
      },
    ],
  },
  {
    id: 'Q34',
    question: 'What are the acknowledgment and remediation SLAs for Severity 2 High and Severity 3 Moderate incidents?',
    category: 'direct',
    referenceAnswer: 'Severity 2 has a 1-hour acknowledgment SLA and 12-hour remediation plan; Severity 3 has a 4-business-hour acknowledgment SLA.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'corporate_security_policy_manual.md',
        anchorSubstring: 'Severity 2 (High)',
      },
    ],
  },
  {
    id: 'Q35',
    question: 'How are contractors required to connect remotely when accessing Internal or Confidential environments?',
    category: 'semantic',
    referenceAnswer: 'Contractors must complete annual security training and connect exclusively through zero-trust identity-aware proxy tunnels rather than split-tunnel VPNs.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'corporate_security_policy_manual.md',
        anchorSubstring: 'zero-trust identity-aware proxy tunnels',
      },
    ],
  },
  {
    id: 'Q36',
    question: 'What is the maximum DC bonding resistance allowed between the HX-400 skid frame and facility ground?',
    category: 'numerical_table',
    referenceAnswer: 'Equipment bonding straps must exhibit DC resistance below 0.1 ohms.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'equipment_commissioning_guide.pdf',
        anchorSubstring: '0.1 ohms',
      },
    ],
  },
  {
    id: 'Q37',
    question: 'Which manual vent valves are bled during Step 2 of HX-400 commissioning and what PLC firmware checksum is expected in Step 3?',
    category: 'technical_identifier',
    referenceAnswer: 'Bleed high-point manual vent valves V-04 and V-05, and confirm PLC firmware checksum matches v7.3.2-certified.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'equipment_commissioning_guide.pdf',
        anchorSubstring: 'V-04 and V-05',
      },
    ],
  },
  {
    id: 'Q38',
    question: 'What is the allowed coolant flow rate tolerance and trip threshold for the HX-400?',
    category: 'numerical_table',
    referenceAnswer: 'Nominal 140 L/min, allowed tolerance 128 - 155 L/min, trip threshold < 110 L/min.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'equipment_commissioning_guide.pdf',
        anchorSubstring: 'Coolant Flow Rate',
      },
    ],
  },
  {
    id: 'Q39',
    question: 'When emergency depressurization occurs on HX-400, what pressure and fluid temperature must be reached before loosening manifold ports?',
    category: 'direct',
    referenceAnswer: 'Loop pressure gauges must read 0.0 bar and fluid temperature must drop below 35 degrees Celsius.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'equipment_commissioning_guide.pdf',
        anchorSubstring: '0.0 bar',
      },
    ],
  },
  {
    id: 'Q40',
    question: 'Which protocols and ports across the NX-9000 and Meridian security policy require TLS 1.3 encryption?',
    category: 'multi_section',
    referenceAnswer: 'Management HTTPS/REST (TCP 8443), Telemetry gRPC (TCP 9443), and Syslog Audit Forwarding to the WORM SIEM (TCP 6514) all use TLS 1.3.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: 'TLS 1.3 (HTTP/2)',
      },
      {
        documentName: 'corporate_security_policy_manual.md',
        anchorSubstring: 'TLS 1.3 (port 6514)',
      },
    ],
  },
  {
    id: 'Q41',
    question: 'Compare grounding resistance limits between the HelixNet NX-9000 chassis and the HX-400 industrial skid frame.',
    category: 'multi_section',
    referenceAnswer: 'HelixNet NX-9000 earth resistance must not exceed 1.5 ohms, whereas HX-400 equipment bonding straps must exhibit DC resistance below 0.1 ohms.',
    expectedAbstention: false,
    groundTruthAnchors: [
      {
        documentName: 'enterprise_network_installation_manual.md',
        anchorSubstring: '1.5 ohms',
      },
      {
        documentName: 'equipment_commissioning_guide.pdf',
        anchorSubstring: '0.1 ohms',
      },
    ],
  },
  {
    id: 'Q42',
    question: 'What is the approved corporate travel reimbursement daily meal limit for international engineering visits?',
    category: 'insufficient_evidence',
    referenceAnswer: 'Insufficient evidence: travel reimbursement and meal limits are not present in the indexed documents.',
    expectedAbstention: true,
    groundTruthAnchors: [],
  },
];

export const SAMPLE_DEMO_PROMPTS = [
  'What causes C++ SDK error E-4021 and how is it resolved?',
  'Compare the current API token rotation schedule with the legacy 2023 requirement.',
  'What are the pressure trip threshold and VFD capacitor discharge wait time for HX-400?',
  'Which TCP port and encryption protocol forward audit logs to the immutable SIEM?',
  'Compare grounding resistance limits between the NX-9000 chassis and HX-400 skid.',
  'What is the employee home-office ergonomic stipend policy?',
];

