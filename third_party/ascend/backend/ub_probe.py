"""Collect UB evidence from one real compiler invocation in a tuning group."""

import re
import subprocess
from contextlib import contextmanager
from contextvars import ContextVar

_active_probe = ContextVar("ascend_ub_probe", default=None)


def active_ub_probe():
    return _active_probe.get()


def run_ub_probe(run, cmd, compiler_help, *, register_based):
    """Prefer advertised pass names. Some compiler versions omit the pass list from help."""
    plain = "hivm-plan-memory"
    regbase = "hivm-plan-memory-regbase"
    advertised = set(re.findall(r"(?<![\w-])(?:--)?(hivm-plan-memory(?:-regbase)?)(?![\w-])", compiler_help))
    stages = [plain]
    if register_based:
        stages = [p for p in (plain, regbase) if not advertised or p in advertised]
    flags = ["--mlir-print-ir-module-scope", "--mlir-disable-threading"]
    size_flag = "--enable-print-memory-allocated-size"
    if size_flag in compiler_help and size_flag not in cmd:
        flags.append(size_flag)

    def invoke(names):
        if (probe := active_ub_probe()) is not None:
            probe["vendor_calls"] = probe.get("vendor_calls", 0) + 1
        return run([*cmd, "--mlir-print-ir-before=" + ",".join(names), *flags])

    try:
        return invoke(stages)
    except subprocess.CalledProcessError as exc:
        # Only retry rejected probe syntax. Compilation failures are evidence.
        if len(stages) != 2 or not 0 < exc.returncode < 128:
            raise
        for stream in (exc.stdout, exc.stderr):
            text = stream.decode(errors="replace") if isinstance(stream, bytes) else (stream or "")
            for line in text.splitlines():
                if regbase in line and re.search(
                        r"unknown|unrecognized|not (?:a |an )?(?:valid|registered)|"
                        r"invalid|not found|cannot find|could not find|no such", line, re.I):
                    return invoke([plain])
        raise


@contextmanager
def capture_ub_probe():
    evidence = {}
    token = _active_probe.set(evidence)
    try:
        yield evidence
    finally:
        _active_probe.reset(token)
