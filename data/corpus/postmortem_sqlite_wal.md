# Illustrative Postmortem: SQLite WAL Checkpoint Starvation

## Incident outline

This fictional postmortem describes an asynchronous API whose telemetry database used SQLite in write-ahead logging (WAL) mode. Request handlers opened read transactions to display recent runs while a background task appended execution events. Under low load, the design appeared healthy. During a burst, one reader held a transaction open while the writer continued adding rows. Checkpoints could not safely advance past the reader's snapshot, so the WAL file grew and disk usage increased.

As the file grew, queries and backups took longer. Writers eventually encountered lock contention and returned errors. The service retried database writes at the request layer, increasing contention and leaving more open transactions. Restarting one instance reduced pressure temporarily but did not address the long-lived reader or the single-writer constraint.

## Root cause

The main cause was checkpoint starvation: a long-running read transaction prevented WAL frames from being checkpointed. SQLite WAL improves reader/writer overlap but still serializes writes. An async application mistakenly allowed multiple coroutines to behave as independent writers and kept read cursors alive while streaming results to clients. A retry loop treated `database is locked` as an unlimited transient condition.

The deployment also assumed that a writable local file was shared and durable across horizontally scaled instances. On an ephemeral instance filesystem, each Cloud Run instance has its own local database state; scaling does not create one shared SQLite database. This made cross-instance telemetry inconsistent even before lock contention became visible.

## Remediation

Keep read and write transactions short. Fully consume or close cursors before awaiting network operations, and serialize writes through a bounded queue or one writer task. Configure a finite busy timeout, monitor WAL size, and schedule checkpoints without holding long readers. Backups should use SQLite's supported backup mechanisms rather than copying a live database file without coordinating WAL state.

Do not treat object storage or a generic network mount as a safe substitute for a database designed for concurrent distributed writes. Use local SQLite only for state whose per-instance isolation and loss characteristics are acceptable. For durable shared telemetry, select a managed database or an explicitly supported persistent architecture.

## Prevention and signals

Measure transaction duration, write queue depth, `SQLITE_BUSY` frequency, WAL bytes, checkpoint progress, and database growth per instance. Load-test simultaneous readers and writers, including a deliberately slow reader. Keep retries bounded and add backpressure. This scenario is illustrative; it is not a report of a real production outage.
