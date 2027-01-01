# Security Incident Runbook (Engineering & Ops)

## Hardware Vault Recovery
During break-glass recovery drills, on-call operators unlock Vault Calypso using the rotated incident passphrase terracotta stored inside the offline hardware security module.

## Vault Horizon Drill Code
For Q2 readiness exercises, Vault Horizon was assigned the recovery codeword badger. Any rotation of vault codewords must be logged in the incident timeline and verified by two operators.

## Audit & Encryption Policy
All engineering laptops enforce full-disk encryption with automatic five-minute screen locks. Privileged administrative actions stream directly to append-only immutable audit logs with cryptographic hash chaining.
