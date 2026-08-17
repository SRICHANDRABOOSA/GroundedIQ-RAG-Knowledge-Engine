# RAG eval 20260817T201111Z

- Faithfulness: **0.842**
- Context recall@4: **1.000**
- Context precision@4: **0.406**
- Answer token F1: **0.381**

| id | faith | recall | precision | f1 | sources |
| --- | --- | --- | --- | --- | --- |
| refund-window | 0.75 | 1.0 | 0.5 | 0.429 | refund-policy.md;pricing-faq.md;employee-handbook.md;sla.md |
| uptime | 0.833 | 1.0 | 0.25 | 0.273 | sla.md;api-getting-started.md;refund-policy.md;pricing-faq.md |
| sev1 | 0.8 | 1.0 | 0.25 | 0.377 | sla.md;employee-handbook.md;pricing-faq.md;api-getting-started.md |
| rate-limit | 0.857 | 1.0 | 0.5 | 0.292 | api-getting-started.md;pricing-faq.md;refund-policy.md;employee-handbook.md |
| sandbox | 0.889 | 1.0 | 0.25 | 0.4 | api-getting-started.md;refund-policy.md;employee-handbook.md;sla.md |
| ai-policy | 0.857 | 1.0 | 0.25 | 0.405 | employee-handbook.md;sla.md;refund-policy.md;api-getting-started.md |
| standard-price | 0.75 | 1.0 | 0.25 | 0.429 | pricing-faq.md;refund-policy.md;sla.md;api-getting-started.md |
| unknown | 1.0 | 1.0 | 1.0 | 0.444 | sla.md;employee-handbook.md;refund-policy.md;pricing-faq.md |
