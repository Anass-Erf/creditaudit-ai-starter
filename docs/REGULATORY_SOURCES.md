# Regulatory source register — evidence-registry-1.0

Source review date: **2026-12-03**. This register documents references and access
limitations, not a legal opinion. The audit runs offline against versioned engineering
rules; it does not fetch or reinterpret laws automatically. Legal applicability requires
actual deployment, jurisdiction and processing context, none of which is established
by this research dataset or the developer's location. No legal rule returns PASS.

## Morocco: Loi 09-08, Article 11

Primary source: [DGSSI official PDF](https://www.dgssi.gov.ma/sites/default/files/legislative/brochure/2023-07/loi%2009-08.pdf),
Bulletin officiel no. 5714, 5 March 2009, printed page 349 / PDF page 5.
The PDF was downloaded and Article 11 visually inspected because its extracted text
had an unusable character encoding.

Article 11 addresses automated personality assessment as a basis for judicial decisions
and certain other decisions producing legal effects. It qualifies what counts as solely
automated: contractual decisions where the person can present observations, and decisions
satisfying the person's requests, are addressed in its final paragraph. A blanket ban on
all automated processing would misstate this provision.

`LAW-MA-011`: applicability **unknown**, finding **REVIEW_REQUIRED**. No deployment,
decision procedure, applicable exception analysis or actual reviewer evidence is supplied.
The internal engineering checklist does not establish compliance with this law.

## EU comparison: GDPR Article 22

Primary canonical reference: [Regulation (EU) 2016/679](https://eur-lex.europa.eu/eli/reg/2016/679/oj).
Direct HTML/PDF requests were blocked by a JavaScript verification challenge. The official
EUR-Lex search-indexed text of Article 22 was inspected via the
[consolidated document record](https://eur-lex.europa.eu/eli/reg/2016/679) and
[official indexed record](https://eur-lex.europa.eu/legal-content/EN/ALL/?%3Btid=+111270262&uri=celex%3A32016R0679).
No claim is made that a fresh full consolidated PDF was retrieved successfully.

Article 22(1) concerns solely automated decisions producing legal or similarly significant
effects. Paragraph 2 addresses contract necessity, authorization by Union/Member State law
with safeguards, and explicit consent. Paragraph 3 requires safeguards, including human
intervention, expressing a viewpoint and contesting a decision, for paragraph 2(a)/(c).
Paragraph 4 separately limits use of special-category data. These are qualified provisions,
not a universal prohibition or automatic exemption for this prototype.

`LAW-EU-022`: applicability **reference_only**, finding **NOT_ASSESSED**. EU territorial
and material scope, legal grounds, exceptions and organizational safeguards are not
established. Missing human-review evidence cannot be replaced by a software disclaimer.

## EU comparison: AI Act and current application dates

Primary canonical reference: [Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj).
Direct EUR-Lex access again presented a verification challenge. The following official
Commission pages were inspected instead, including the displayed provisions rather than
relying only on summaries:

- [Annex III, point 5(b)](https://ai-act-service-desk.ec.europa.eu/en/ai-act/annex-3):
  natural-person creditworthiness assessment/credit scoring, with the financial-fraud
  detection exception.
- [Article 9](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-9): ongoing
  risk-management requirements for high-risk systems.
- [Article 14](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-14): human
  oversight, including understanding limitations, interpreting outputs, avoiding
  over-reliance, and the ability to disregard/override or interrupt operation.
- [Article 113](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-113) and the
  [Commission application timeline](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai).

**Version/date distinction:** the service desk identifies its displayed text as based on
consolidation at 27 July 2026 and marks Digital Omnibus amendments. Its Article 113(c)
shows **2 December 2027** for Annex III/Article 6(2) high-risk requirements and
**2 August 2028** for Annex I/Article 6(1). The Commission timeline likewise reports the
amending package entering into force on 27 July 2026. The original general application
date of 2 August 2026 must not be treated as the date for every requirement. The amended
consolidated EUR-Lex text was not independently downloaded; a legal reviewer should
verify the authentic instruments, transitional provisions and deployment-specific scope.

`LAW-EU-AIA`: applicability **reference_only**, finding **NOT_ASSESSED**. Listing a
credit-related use case does not establish that this research workflow is legally a
high-risk deployed system. Artifact availability does not demonstrate an organizational
risk-management system, conformity assessment, or meaningful human oversight.

## Engineering controls versus law

`AUD-001` through `AUD-008` are explicitly **internal engineering evidence checks**,
not translations of legal requirements into an automated compliance certificate.
Their source is [the Phase 4 specification](PHASE_04_FAIRNESS_REGULATORY.md).
PASS means only that the stated artifact-level check succeeded. Human-review control
`AUD-006` stays REVIEW_REQUIRED because no actual reviewer record is supplied; the CLI
has no fabricated reviewer or automatic sign-off feature. Organizational procedures,
legal scope and full compliance are not assessed by this implementation.

Future source updates require an explicit review and registry/version change. A source
review date records when these references were inspected, not that they remain current
indefinitely.
