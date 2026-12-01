# RBI Digital Lending Transparency and Data Controls

## Roles and accountability

Digital lending can involve a regulated entity (RE), a lending service provider (LSP), and a digital lending application (DLA). Outsourcing customer-facing technology does not remove the regulated lender's accountability for its lending activity, customer treatment, and applicable compliance obligations. Product systems should identify which entity makes the credit decision, which entity disburses funds, who services the account, and where the customer can raise a complaint.

Before a digital loan contract is executed, the borrower should receive the prescribed Key Fact Statement (KFS) in a standardized format. Relevant cost information, including the annual percentage rate (APR), should be presented clearly so a borrower can understand the all-inclusive cost. Digitally signed loan documents and key terms should be delivered to the borrower's registered contact channel. Software should version these disclosures, preserve evidence of delivery and consent, and associate them with the exact loan offer accepted.

## Disbursement, repayment, and consent

RBI directions generally require loan disbursement to flow to the borrower's bank account, subject to specified exceptions such as statutory or regulatory directions, co-lending flows, or end-use disbursements. Repayment should generally be made directly to the regulated lender rather than routed through an LSP's pass-through account. A payment architecture should clearly identify the recipient, reconcile transfers, and avoid adding unauthorized intermediaries to fund flows.

Collection of borrower data by a DLA or LSP should be need-based and supported by prior, explicit consent with an audit trail. The directions restrict indiscriminate access to mobile resources such as contact lists, call logs, and media. A one-time permission for a facility such as camera, microphone, or location may be relevant to onboarding or KYC only when necessary and explicitly consented to. Borrowers need controls to grant or deny specific uses, revoke consent where applicable, and seek deletion where permitted by law.

## Engineering and governance

Maintain a data inventory that maps each field to a lending purpose, legal basis, storage location, retention period, and recipient. Keep borrower data out of model prompts unless it is required and authorized. Separate operational analytics from directly identifying records, apply least privilege, encrypt data in transit and at rest, and log access to sensitive lending records. The RE remains responsible for ensuring the LSP/DLA arrangement provides appropriate privacy and security controls.

Regulatory requirements and exemptions depend on the exact product, entity, and current RBI directions. Compliance teams should validate implementation against the current consolidated directions and amendments; this summary is not legal advice and does not replace a lender's formal compliance assessment.

## Reference

RBI Master Directions on Digital Lending: https://www.rbi.org.in/scripts/BS_ViewMasDirections.aspx?id=12382
