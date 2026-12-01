from __future__ import annotations

import ast
import asyncio
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

MAX_CODE_LENGTH = 12_000
MAX_STDOUT_CHARS = 16_384
MAX_STDERR_CHARS = 8_192
LINUX_RLIMIT_AS_BYTES = 512 * 1024 * 1024

_ALLOWED_IMPORT_ROOTS = frozenset(
    {
        "math",
        "statistics",
        "decimal",
        "fractions",
        "datetime",
        "json",
        "itertools",
        "functools",
        "collections",
        "re",
        "numpy",
        "scipy",
        "sympy",
    }
)
_BLOCKED_CALLS = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "dir",
        "memoryview",
    }
)
_BLOCKED_DUNDERS = frozenset(
    {
        "__class__",
        "__bases__",
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "__code__",
        "__mro__",
        "__dict__",
    }
)
_PYTHON_FENCE_RE = re.compile(
    r"```(?:python)?[ \t]*\r?\n(.*?)```",
    flags=re.IGNORECASE | re.DOTALL,
)


class PythonSandboxResult(BaseModel):
    allowed: bool
    exit_code: int
    stdout: str = Field(max_length=MAX_STDOUT_CHARS)
    stderr: str = Field(max_length=MAX_STDERR_CHARS)
    timed_out: bool
    latency_ms: float = Field(ge=0.0)
    rejection_reason: str | None = None
    code_executed: str


class _PolicyViolation(Exception):
    pass


class _CodePolicyVisitor(ast.NodeVisitor):
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".", maxsplit=1)[0]
            if root not in _ALLOWED_IMPORT_ROOTS:
                raise _PolicyViolation(f"Import is not allowed: {alias.name}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            raise _PolicyViolation("Relative imports are not allowed")
        module = node.module or ""
        root = module.split(".", maxsplit=1)[0]
        if root not in _ALLOWED_IMPORT_ROOTS:
            raise _PolicyViolation(f"Import is not allowed: {module or '<unknown>'}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_CALLS:
            raise _PolicyViolation(f"Call is not allowed: {node.func.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _BLOCKED_DUNDERS:
            raise _PolicyViolation(f"Dunder attribute is not allowed: {node.attr}")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in _BLOCKED_CALLS:
            raise _PolicyViolation(f"Blocked name is not allowed: {node.id}")
        if node.id in _BLOCKED_DUNDERS:
            raise _PolicyViolation(f"Dunder name is not allowed: {node.id}")
        self.generic_visit(node)


def extract_python_code(text: str) -> str:
    match = _PYTHON_FENCE_RE.search(text)
    if match is not None:
        return match.group(1).strip()
    return text.strip()


def validate_code_ast(code: str) -> tuple[bool, str | None]:
    if len(code) > MAX_CODE_LENGTH:
        return False, f"Code exceeds the {MAX_CODE_LENGTH}-character limit"
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return False, f"Invalid Python syntax: {exc}"
    try:
        _CodePolicyVisitor().visit(tree)
    except _PolicyViolation as exc:
        return False, str(exc)
    return True, None


def _decode_output(data: bytes, max_chars: int) -> str:
    return data.decode("utf-8", errors="replace")[:max_chars]


def _minimal_child_environment() -> dict[str, str]:
    environment = {
        key: os.environ[key]
        for key in ("SYSTEMROOT", "COMSPEC", "TEMP", "TMP", "PATH")
        if key in os.environ
    }
    environment.update(
        {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    return environment


async def execute_python_sandbox(
    code: str, *, timeout_seconds: float = 5.0
) -> PythonSandboxResult:
    started = time.perf_counter()
    if (
        isinstance(timeout_seconds, bool)
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0.0
    ):
        raise ValueError("timeout_seconds must be finite and positive")

    cleaned_code = extract_python_code(code)
    allowed, rejection_reason = validate_code_ast(cleaned_code)
    if not allowed:
        return PythonSandboxResult(
            allowed=False,
            exit_code=-1,
            stdout="",
            stderr="",
            timed_out=False,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            rejection_reason=rejection_reason,
            code_executed=cleaned_code,
        )

    with tempfile.TemporaryDirectory() as working_directory:
        process_options: dict[str, Any] = {
            "cwd": Path(working_directory),
            "env": _minimal_child_environment(),
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if sys.platform.startswith("linux"):
            import resource

            def set_linux_resource_limits() -> None:
                resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
                resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
                resource.setrlimit(
                    resource.RLIMIT_AS,
                    (LINUX_RLIMIT_AS_BYTES, LINUX_RLIMIT_AS_BYTES),
                )

            process_options["preexec_fn"] = set_linux_resource_limits

        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-c",
            cleaned_code,
            **process_options,
        )
        communication = asyncio.create_task(process.communicate())
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                asyncio.shield(communication),
                timeout=timeout_seconds,
            )
        except asyncio.TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()
            stdout_bytes, _ = await communication
            return PythonSandboxResult(
                allowed=True,
                exit_code=-9,
                stdout=_decode_output(stdout_bytes, MAX_STDOUT_CHARS),
                stderr=f"Execution timed out after {timeout_seconds:.1f}s",
                timed_out=True,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                code_executed=cleaned_code,
            )
        except asyncio.CancelledError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()
            await communication
            raise

    if process.returncode is None:
        raise RuntimeError("Sandbox process exited without a return code")
    return PythonSandboxResult(
        allowed=True,
        exit_code=process.returncode,
        stdout=_decode_output(stdout_bytes, MAX_STDOUT_CHARS),
        stderr=_decode_output(stderr_bytes, MAX_STDERR_CHARS),
        timed_out=False,
        latency_ms=(time.perf_counter() - started) * 1000.0,
        code_executed=cleaned_code,
    )
