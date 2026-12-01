# SEBI Cybersecurity and Cyber-Resilience Framework Principles

## Governance and critical systems

SEBI's Cybersecurity and Cyber Resilience Framework (CSCRF) establishes expectations for cybersecurity governance among applicable SEBI-regulated entities. It emphasizes identifying and classifying critical systems, assigning accountability, assessing risks, and maintaining controls appropriate to the entity's category and exposure. A cloud-hosted application may still support a regulated entity's critical operations; moving a workload to a provider does not by itself remove the entity's governance responsibility.

A regulated entity should maintain an inventory of applications, data stores, identities, network paths, vendors, and recovery dependencies. Classify systems by the effect of compromise or outage on core operations, services, and regulated data. Use that classification to prioritize vulnerability management, access reviews, monitoring, business continuity, and resilience testing. Board or senior-management oversight should follow the framework's applicable governance requirements.

## Security testing and incident readiness

The framework includes risk assessment, security controls, vulnerability assessment and penetration testing for applicable systems, incident reporting, and a Cyber Crisis Management Plan. The exact frequency, scope, certification requirements, reporting channel, and deadlines depend on the entity classification and current amendments. Do not treat one category's requirements as universal for all regulated entities.

A practical technical program uses least-privilege access, strong authentication, key rotation, encrypted communications, secure software delivery, patch management, centralized audit logs, and tested backups. Risk assessments should include third-party and cloud dependencies. Incident playbooks should identify decision makers, evidence preservation, containment steps, recovery priorities, communication channels, and regulator notification responsibilities. Tabletop and technical exercises should test loss of identity services, data exfiltration, ransomware, and prolonged provider outage.

## Resilience metrics

Measure recovery time, recovery point, vulnerability age, privileged-access anomalies, backup restore success, incident detection time, and dependency health. Test that alerting works during a partial outage and that critical services can fail over without bypassing security controls. Ensure logs are retained with access controls and enough context to reconstruct security-relevant events, while minimizing unnecessary personal data.

The CSCRF and its implementation guidance are periodically updated. A regulated entity should map controls to the latest official framework, applicable category, and its own board-approved risk posture. This note is an engineering orientation, not a substitute for the official framework or a compliance opinion.

## Reference

SEBI CSCRF for regulated entities: https://www.sebi.gov.in/legal/circulars/aug-2024/cybersecurity-and-cyber-resilience-framework-cscrf-for-sebi-regulated-entities-res-_85964.html

Cloud adoption should be included in the asset inventory and risk assessment, including identity federation, key management, backup location, provider support access, and exit procedures. Test restoration from backups and recovery of critical audit logs, not just whether a backup job completed. Record exceptions, compensating controls, owners, and review dates so that an audit can distinguish a documented risk decision from an untracked gap.
