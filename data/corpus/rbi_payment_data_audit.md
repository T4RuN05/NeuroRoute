# RBI Payment Data Localization and Audit Trails

## Scope of payment-system data

RBI's 2018 direction on storage of payment system data requires system providers to store the entire data relating to payment systems they operate in systems located in India, subject to the direction's terms and subsequent clarifications. The scope includes end-to-end transaction details and information collected, carried, or processed as part of payment instructions. Examples can include customer identifiers, payer and beneficiary account details, payment credentials, transaction references, timestamps, and amounts. The precise applicability depends on the regulated role and data flow.

The direction does not mean every business dataset in every sector has the same localization rule. Nor does it mean processing outside India is universally prohibited. RBI FAQs describe circumstances in which processing abroad may occur, with payment data required to be stored in India afterward and foreign copies deleted or brought back within the clarified timeframe. The applicable timing and treatment of foreign legs should be checked against the current official FAQ and the specific architecture.

## Traceability by design

Map each payment event from the user interface through the payment service provider, bank, and settlement process. Retain the identifiers needed to reconstruct the transaction lifecycle and handle disputes, but do not log authentication secrets such as PINs or one-time passwords in application logs. Store the minimum required personal data, encrypt it, restrict staff access, and maintain tamper-evident audit records for changes to payment state.

Data-flow diagrams should identify where data is collected, processed, stored, backed up, and accessed by support personnel. Cloud region selection, telemetry exporters, third-party fraud services, and disaster-recovery copies can all create cross-border data movement. The system should document and review each flow rather than assume that a primary database region alone proves compliance.

## Audit and incident response

For each payment, retain a stable transaction ID, event timestamps, system actor, status change, and reconciliation reference. Make audit events append-only where practical, monitor for missing or duplicated records, and reconcile source files against internal ledgers. Define a retention schedule that balances dispute handling, legal requirements, and data minimization. Incident response should identify whether payment data was exposed, where replicas exist, and which regulator or customer notification duties apply.

The legal and technical scope can depend on whether an organization is a payment system operator, a participant, or a service provider. Confirm current RBI directions and FAQs with compliance counsel before designing cross-border processing or deletion workflows.

## References

RBI Storage of Payment System Data notification: https://www.rbi.org.in/scripts/FS_Notification.aspx?Id=11244
RBI FAQ on Storage of Payment System Data: https://www.rbi.org.in/scripts/FS_FAQs.aspx?Id=130
