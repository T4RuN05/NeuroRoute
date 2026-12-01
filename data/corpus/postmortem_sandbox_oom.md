# Illustrative Postmortem: Sandbox OOM and Thread Oversubscription

## Scenario

This fictional postmortem concerns a Python execution service that ran user-submitted calculations in subprocesses. A large input triggered a memory-heavy operation, and the child process exceeded its container memory limit. The operating system or container runtime terminated it, while the parent waited for a pipe that was not drained promptly. At the same time, numerical libraries created many native threads per request. Under concurrency, the product of request count and thread count saturated CPU and memory.

The service showed intermittent timeouts and container restarts. Developers initially increased the request timeout, but that left more subprocesses alive and increased resource pressure. A per-process memory limit had been configured without considering the parent, imported modules, and multiple concurrent children.

## Root cause

The design relied on a subprocess boundary but lacked a complete resource budget. It did not bound input size, output size, CPU time, memory, process count, or wall-clock time together. The sandbox also inherited a broad environment and filesystem view. Native BLAS/OpenMP libraries chose thread counts independently, so a single task could start many workers; multiplying this by simultaneous API requests caused oversubscription.

An OOM kill can appear as a process exit without a Python exception. The parent must collect the exit code, stderr, timeout state, and resource-limit outcome instead of assuming an empty output is a valid result. The container's memory budget must reserve capacity for the API, model runtime, and supervision process.

## Corrective actions

Use an explicit subprocess timeout and terminate the process group on expiry. Apply operating-system resource controls such as address-space and CPU limits where supported, while recognizing that `RLIMIT_AS` behavior differs by platform and runtime. Restrict imports and filesystem access, sanitize environment variables, cap source and output bytes, and never run untrusted code in the main API process.

Set native numerical thread limits such as `OPENBLAS_NUM_THREADS=1` before importing libraries when single-request latency and predictable concurrency are priorities. Measure peak resident memory under the maximum permitted parallel jobs. Use a queue or semaphore to limit active sandboxes and reject work cleanly when capacity is exhausted.

## Prevention

Test OOM, infinite loops, huge output, child crashes, and cancellation. Record process exit status, runtime, timeout, peak memory where available, and parent queue depth. Increase capacity only after measuring the full container footprint. This scenario is illustrative and does not describe a real service incident.

A supervisor should drain stdout and stderr while the child runs, cap their total bytes, and persist only the output needed for the user result. Cleanup must cover normal completion, timeout, cancellation, and parent exceptions. In container deployments, leave headroom for native libraries and concurrent HTTP requests instead of assigning the entire memory limit to one sandbox child.
