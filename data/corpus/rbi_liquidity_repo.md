# RBI Liquidity Operations and Repo-Rate Transmission

## Policy rate and short-term liquidity

The policy repo rate is the rate at which eligible banks borrow short-term funds from the Reserve Bank of India (RBI) against eligible collateral under the applicable liquidity framework. The standing deposit facility (SDF) and marginal standing facility (MSF) are complementary standing facilities that help manage liquidity conditions and define important parts of the operating corridor. Their exact rates and operational terms are set by RBI and can change after Monetary Policy Committee decisions.

The liquidity adjustment facility (LAF) and related operations help manage short-term liquidity in the banking system. System liquidity can also be influenced by government cash balances, currency demand, foreign exchange operations, reserve requirements, and market conditions. RBI may use repo or variable-rate operations and other instruments to manage liquidity. Engineers building dashboards should distinguish the announced policy stance from observed market rates and from an individual bank's funding cost.

## Transmission to lending and deposit rates

A policy-rate change can influence money-market yields, bank marginal funding costs, deposit pricing, and lending rates, but the transmission is neither instantaneous nor uniform. The pace depends on bank liabilities, loan benchmarks, repricing dates, competition, credit risk, and balance-sheet conditions. An external benchmark-linked loan may reprice differently from a legacy fixed-rate exposure. A causal statement that a specific policy move changed a particular borrower's interest rate requires evidence beyond the announcement itself.

Liquidity and rate data should be timestamped, attributed to the issuing source, and labeled with the relevant tenor and instrument. Avoid comparing a policy rate with a retail loan rate as though they were identical quantities. When showing historical trends, note the observation date, whether rates are effective, weighted averages or policy settings, and any methodology change.

## Data and decision-support design

A financial operations platform should use RBI publications for official policy settings and carefully identify market data sources for observed rates. Store a source URL, publication timestamp, ingestion timestamp, and content hash. If a data feed is delayed, mark it stale instead of substituting a cached value without notice. Risk or lending decisions should not be made from an unverified summary or an AI-generated explanation alone.

This note intentionally avoids a fixed current repo-rate value because it changes over time. Check the latest RBI monetary policy release before publishing live rates or using them in a financial decision. The description is educational and is not a forecast or investment recommendation.

## References

RBI monetary policy: https://www.rbi.org.in/Scripts/BS_ViewBulletin.aspx
RBI policy rates and notifications: https://www.rbi.org.in/
