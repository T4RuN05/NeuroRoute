# SEBI T+1 and Optional T+0 Settlement Architecture

## Rolling settlement concepts

In an equity-market rolling settlement, trade date is denoted T and settlement occurs after a defined number of business days. India's transition to a T+1 cycle was implemented across the market in a phased manner and was completed in January 2023. T+1 became the established settlement cycle for the relevant equity cash-market activity, improving the time between execution and settlement compared with the earlier T+2 cycle.

SEBI also introduced an optional T+0 settlement framework alongside the existing T+1 cycle. The optional path was introduced in a limited beta configuration and later expanded under additional circulars. Its availability, eligible securities, participants, operating windows, price bands, and risk controls are governed by current SEBI and market-infrastructure rules. A product team must not assume that every security or broker supports T+0 simply because the framework exists.

## System design implications

Settlement timing affects clearing, funds and securities availability, reconciliation, exception handling, and customer communications. A trading application should make the selected settlement cycle explicit, validate eligibility before accepting an order, and capture the relevant exchange and clearing-corporation references. Do not silently relabel a T+1 trade as T+0 or infer the cycle from a user-facing timestamp.

The optional shorter cycle can require tighter operational cutoffs and faster processing of funds, securities, and settlement obligations. Systems need clear handling for rejects, partial fills, failed pay-in, corporate actions, and participant-specific restrictions. Immutable event logs help reconcile order acceptance, execution, clearing, and settlement. Customer interfaces should disclose the applicable cycle and any operational dependencies before order placement.

## Operational and regulatory review

Market infrastructure institutions and brokers publish technical and operational details that implement the framework. These may evolve, so production code should use effective-date-aware configuration rather than hard-coding an old list of eligible securities. Monitoring should track settlement failures, delays, stale reference data, and inconsistent status across connected systems. Any availability or routing claim should be grounded in the current exchange and broker integration.

This is a high-level architecture note, not a trading instruction or a legal determination of eligibility. Before offering an optional settlement cycle, a broker or technology provider should verify the latest SEBI circular, exchange procedures, clearing-corporation rules, and its own authorization.

## References

SEBI T+0 settlement framework: https://www.sebi.gov.in/sebi_data/attachdocs/mar-2024/1711019839112.pdf
SEBI optional T+0 scope update: https://www.sebi.gov.in/legal/circulars/dec-2024/enhancement-in-the-scope-of-optional-t-0-rolling-settlement-cycle-in-addition-to-the-existing-t-1-settlement-cycle-in-equity-cash-markets_89443.html
