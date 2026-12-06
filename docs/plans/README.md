# Plans archive

`archive/` holds design plans that preceded the current implementation. They
are history, not documentation: unmaintained, partly bilingual, and not a
description of current behaviour. Links inside them may point at files that
have since moved or been removed, and nobody fixes them.

- They are excluded from the published site (`exclude_docs` in `mkdocs.yml`),
  from the link checker (which scans the built site and `README.md`), and from
  the documentation gate (`scripts/check_docs.py`).
- The current contracts live in
  [architecture](../development/architecture.md) and the API reference.
- New design proposals go in a GitHub issue; see
  [Design proposals](../development/contributing.md#design-proposals).
