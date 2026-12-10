# Duplicate-content report (DRY RUN: nothing was changed)

33 documents, 400 chunks. 1 groups of exactly identical chunks (2 chunks, 1 surplus copies).

## Proposed plan (needs approval)
Delete 0 documents (0 chunks): 400 chunks would remain. deleting a document cascades to its chunks, so those chunks' BGE-small (384) and BGE-M3 (1024) vectors are removed with them.

## 1. Mirrors: a GitHub copy of a file that is already indexed from another source
Canonical = the existing record (it is the one that carries the public flag and the seed provenance). The GitHub copy is deleted and its identity is kept as an alias on the canonical record (`metadata.also_at`), and GitHub sync skips a path that is an alias.

| canonical | visibility | copy | visibility | copy chunks | identical | only in canonical | only in copy |
|---|---|---|---|---|---|---|---|

## 2. Framework-template READMEs (no project content)
Proposed: delete; GitHub sync should not index a template-only README.

| document | chunks | chars | project |
|---|---|---|---|

## 3. Identical chunks shared by unrelated documents (kept)
1 group(s).

- chunks [624, 688]: github:ChitrakshSuri/ai-medical-chatbot/README.md | github:ChitrakshSuri/n8n-creator-voice-model/README.md

## 4. Similar but different (cosine >= 0.95, text differs; kept)
2 pair(s).

- chunks [502, 672] similarity 0.95: github:ChitrakshSuri/ai-medical-chatbot-with-vision-voice/README.md | github:ChitrakshSuri/RAG-With-Multiple-Data-Source-Using-Langchain/README.md
- chunks [623, 687] similarity 0.979: github:ChitrakshSuri/ai-medical-chatbot/README.md | github:ChitrakshSuri/n8n-creator-voice-model/README.md
