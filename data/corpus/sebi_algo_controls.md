# SEBI Algorithmic Trading Controls and Kill-Switch Design

## Authorization and traceability

Algorithmic order flow in Indian securities markets is subject to SEBI requirements and exchange procedures that can vary by participant and implementation. Brokers must follow the applicable approval process for algorithms and ensure that orders can be attributed to the relevant client, broker, and approved algorithm. A durable order trail should retain the identifier, time, instrument, side, quantity, price, approval context, and outcome needed for supervision and reconstruction.

Recent retail-algorithm controls described by SEBI include secure and attributable API access, controls over open APIs, unique keys or identifiers, static IP whitelisting in applicable configurations, strong authentication such as OAuth and two-factor authentication, and use of empaneled providers where required. Exact applicability and transition arrangements should be checked in the current circular and exchange implementation notices rather than copied from a summary.

## Throttling and emergency halt

An order-throttling control limits order submissions per client, strategy, or broker within a defined interval. It can reduce runaway order bursts and protect exchange and broker infrastructure. Set thresholds from approved configuration, make rejection behavior explicit, and alert on repeated breaches. Throttling is not a substitute for risk checks on quantity, notional exposure, price bands, position limits, or market status.

A kill switch is an emergency control that stops new algorithmic activity when pre-defined abnormal conditions occur or an authorized operator activates it. It should be independent of the strategy process where practical, authenticated, auditable, and tested in realistic failure scenarios. A halt should block new order placement and define how open orders are treated under exchange and broker rules; canceling, modifying, or leaving an order open is not interchangeable behavior. Preserve the trigger reason and operator identity in the audit trail.

## Defensive engineering

Use idempotent order requests, bounded retries, duplicate detection, and a monotonic state machine. A network timeout after an order submission is ambiguous: query authoritative order status before resubmitting. Monitor rates of rejects, cancels, duplicate IDs, latency, and exposure. Separate sandbox testing from live credentials and require explicit activation controls for production strategies.

Regulatory classification, registration and approval obligations depend on the service, strategy, and role of each entity. Consult current SEBI rules, exchange requirements, and compliance professionals before enabling retail algorithmic trading. This document describes engineering safeguards and is not legal advice or authorization to trade.

## Reference

SEBI algorithmic trading circular (official attachment): https://www.sebi.gov.in/sebi_data/attachdocs/feb-2025/1738665456458.pdf
