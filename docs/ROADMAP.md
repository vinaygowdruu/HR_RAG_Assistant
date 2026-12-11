# Roadmap

Planned improvements, roughly one per day. Ticked items are done.

## Retrieval and answer quality
- [ ] 1. Multi-query retrieval: generate 3 rephrasings of the question and fuse their results
- [ ] 2. Parent-child chunks: search small chunks, return the parent section
- [ ] 3. Metadata filters (category, document) in the chat API
- [ ] 4. Self-RAG support check: LLM pass that verifies each sentence against its source
- [ ] 5. Conflicting-policy detection that returns status `conflicting`
- [ ] 6. Semantic answer cache for near-identical questions
- [ ] 7. Prompt v2 with an eval comparison against v1

## Evaluation
- [ ] 8. Grow the golden dataset from 53 to 150 questions
- [ ] 9. Ragas scores in CI, posted on pull requests
- [ ] 10. Table-heavy question category (per diem, hotel limits)

## Backend and operations
- [ ] 11. Alembic database migrations
- [ ] 12. Redis-backed rate limiting for multi-instance deployments
- [ ] 13. Prometheus `/metrics` endpoint and a starter Grafana dashboard
- [ ] 14. JWT validation against the identity provider's JWKS (real SSO)
- [ ] 15. Presidio PII redaction enabled, with tests
- [ ] 16. Locust load test and performance report
- [ ] 17. Pre-commit hooks (ruff, type checks) and a coverage badge

## Features
- [ ] 18. Kannada and Hindi questions with bge-m3 multilingual embeddings
- [ ] 19. HR ticket handoff: draft a ticket from an unanswered question
- [ ] 20. Document version diff: show what changed between policy versions
- [ ] 21. Admin review page for chunks flagged as suspicious at ingestion

## Web app
- [ ] 22. Rename threads in the sidebar and a dark-mode toggle
- [ ] 23. Export a conversation to PDF or Markdown with citations
- [ ] 24. Usage analytics page: top questions, abstention trend, feedback over time

## Shipping
- [ ] 25. Deploy to Google Cloud Run + Cloud SQL, add a live demo link, tag release v0.2
