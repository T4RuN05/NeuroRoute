# Cloud Run Cold Starts, ONNX Warmup, and SQLite WAL

## Keep startup work predictable

A service that loads an ONNX embedding model on the first user request pays its image, filesystem, runtime, and model-initialization costs on the latency-sensitive path. Build the required FastEmbed model files into a controlled image layer or a verified cache volume where licensing and deployment policy permit. At startup, load the model and run a small warmup inference before marking the instance ready. Pin the model revision and validate checksums so an online cache refresh does not silently change production behavior.

Cloud Run instances can scale to zero and new instances can start under bursts. A pre-baked cache avoids a large first-request download, but it does not eliminate container startup, Python import, or ONNX session creation. Use startup probes with realistic timeouts, measure cold and warm starts separately, and avoid using readiness as a proxy for first-request latency. One worker per instance can simplify singleton model memory and SQLite locking; increase concurrency only after measuring memory and queueing.

## SQLite WAL constraints

SQLite write-ahead logging allows readers and one writer to proceed more effectively than rollback-journal mode, but it does not create multiple concurrent writers. Long-running read transactions can prevent checkpoints from advancing and allow the WAL file to grow. Under async traffic, serialize or bound writes, keep transactions short, index hot queries, and monitor WAL size and checkpoint results. Configure busy timeouts and handle lock contention explicitly instead of retrying an entire request indefinitely.

Cloud Run's ordinary writable container filesystem is instance-local and ephemeral. A local SQLite database is therefore suitable only for state whose loss and per-instance isolation are acceptable. It is not a shared durable database across scaled instances. For durable shared telemetry, use a managed database or a storage design intended for concurrent distributed access. Do not assume that mounting an object store makes SQLite locking safe.

## Regional and resource sizing

Choose a Cloud Run region such as `asia-south1` based on user latency, service availability, data-residency obligations, and the locations of dependent services. A local embedded model consumes RAM and CPU on every active instance; set ONNX thread counts deliberately to avoid oversubscription. Track resident memory after warmup and ensure autoscaling limits do not multiply memory use beyond the service budget.

## References

Cloud Run health checks: https://cloud.google.com/run/docs/configuring/healthchecks
Cloud Run container contract: https://cloud.google.com/run/docs/container-contract
