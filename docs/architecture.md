# Architecture and Security Boundaries

## Processing flow

```mermaid
flowchart TD
    A[CSV / Excel upload] --> B[REST or authenticated A2A transport]
    B --> C[Session ownership check]
    C --> D[Sheet and column detection]
    D --> E[Ticket summarization and embeddings]
    E --> F[UMAP and HDBSCAN clustering]
    F --> G[SQLite session analytics]
    G --> H[Read-only SQL tool]
    H --> I[Charts and Excel reports]
    I --> J[Encrypted session persistence]
```

## Security controls in this branch

- REST API-key validation fails closed if either the configured secret or supplied header is absent.
- A2A is a separately mounted transport, so it validates the shared API key in message metadata under `api_key`.
- Upload names are regenerated; paths are confined to the configured upload directory; only CSV/XLS/XLSX extensions are accepted; uploads are capped at 25 MB.
- CORS is disabled by default and only allows explicitly configured origins.
- The agent's SQL analytics tool accepts one SELECT statement and returns at most 5,000 rows.
- Key Vault reads use the configured secret client through a defined accessor; Azure model settings are read without forcing import-time KeyError failures.

## Identity limitation

The current application uses a shared service key and client-provided email/hash metadata. A valid service key identifies a trusted client, not the human end user. The supplied email/hash is not independently verified. Add an OIDC/JWT identity provider and derive the user identity server-side before using this design as a multi-tenant production service.

## Verification boundaries

Offline tests cover API-key comparison, upload path confinement, allowed extensions, size/base64 checks, and SQL statement restrictions. CI compiles the Python modules. It does not test live Azure OpenAI, Key Vault permissions, PostgreSQL session persistence, browser CORS deployment, A2A interoperability, or the full clustering pipeline.
