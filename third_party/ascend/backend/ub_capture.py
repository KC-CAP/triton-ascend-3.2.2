"""Isolate A5 trials and pair the original VF and PlanMemory inputs."""
import os
import re
import subprocess
import time
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from .ub_recovery import _ERROR, _PIPELINE_SUMMARY, _text, parse_ub_overflow

trial_phase = ContextVar("ascend_ub_trial_phase", default=None)
trial_cost = ContextVar("ascend_ub_trial_cost", default=None)
_HEADER = re.compile(r"^// -----// IR Dump ([^\n]+)\n", re.M)
_PASS = re.compile(r"\(hivm-plan-memory(?:-regbase)?\)")
_LOCAL = re.compile(r"memref\.alloca?\([^\n]*#hivm\.address_space<ub>")
_END = re.compile(r"^}[ \t]*(?:loc\([^\n]*\))?[ \t]*\r?$", re.M)


@contextmanager
def trial_scope(phase):
    token = trial_phase.set(phase)
    try:
        yield
    finally:
        trial_phase.reset(token)


@contextmanager
def timed_stage(stage):
    row = trial_cost.get()
    if row is None:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    except Exception:
        if stage == "vendor_seconds":
            row["compile_status"] = "vendor_failed"
        raise
    else:
        if stage == "vendor_seconds":
            row["compile_status"] = "vendor_success"
    finally:
        row[stage] = (row.get(stage) or 0.0) + time.perf_counter() - start


def capture_command(cmd, help_text, *, phase="original"):
    """Disable UB fallback for both pools. Only the original needs an IR dump."""
    if phase not in ("original", "expanded"):
        return cmd, "capture_disabled"
    triton_compile = "--enable-triton-kernel-compile=true" in cmd
    if triton_compile and re.search(r"(?<![\w-])--enable-tuning-mode(?=[=\s]|$)", help_text):
        cmd = [arg for arg in cmd if arg.split("=", 1)[0] != "--enable-tuning-mode"]
        cmd.insert(2, "--enable-tuning-mode=true")
    elif phase == "expanded":
        raise RuntimeError("A5 UB rescue requires --enable-tuning-mode to benchmark exact candidates")
    elif triton_compile:
        warnings.warn(
            "A5 compiler does not advertise --enable-tuning-mode. "
            "Original UB overflow may be hidden by vendor fallback.", RuntimeWarning)
    if phase == "expanded":
        return cmd, "expanded_trial"
    if any(arg.startswith("--mlir-print-ir-") for arg in cmd):
        return cmd, "external_dump_options"
    flags = ("--mlir-print-ir-before", "--mlir-print-ir-module-scope", "--mlir-disable-threading")
    if any(flag not in help_text for flag in flags):
        return cmd, "unsupported_dump_flags"
    names = re.findall(r"(?<![\w-])(?:--)?(hivm-plan-memory(?:-regbase)?)(?![\w-])", help_text)
    passes = ",".join(sorted(set(names))) or "hivm-plan-memory"
    if "--vf-fusion-mode" in help_text or "--enable-vf-fusion" in help_text:
        passes = "vf-fusion," + passes
    extra = [
        "--mlir-print-debuginfo"
    ] if "--mlir-print-debuginfo" in help_text and not any(arg.startswith("--mlir-print-debuginfo")
                                                           for arg in cmd) else []
    index = cmd.index("-o") if "-o" in cmd else len(cmd)
    if "--mlir-print-ir-after-failure" in help_text:
        extra.append("--mlir-print-ir-after-failure")
    return [*cmd[:index], flags[0] + "=" + passes, *flags[1:], *extra, *cmd[index:]], None


def sibling_optimizer(compiler):
    path = Path(compiler).resolve().with_name("bishengir-opt")
    return str(path) if path.is_file() and os.access(path, os.X_OK) else None


def _confirm_failure(optimizer, ir, pass_name, diagnostics):
    # Some regbase versions only report the pipeline wrapper. Replay
    # the failed pass once on its original input, never on candidates.
    # A standalone planner cannot safely handle the vendor's backup
    # function. Do not rewrite or execute that module to force a result.
    if not optimizer or "hivm.backup_function" in ir:
        return None
    errors = [_ERROR.fullmatch(line.strip()) for line in diagnostics.splitlines()]
    if not any(errors) or any(e and not _PIPELINE_SUMMARY.fullmatch(e[1]) for e in errors):
        return None
    try:
        with timed_stage("plan_replay_seconds"):
            proc = subprocess.run([optimizer, "--" + pass_name, "-o", os.devnull], input=ir, text=True,
                                  capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None
    if 0 < proc.returncode < 128:
        return parse_ub_overflow(proc.stdout + "\n" + proc.stderr)


def extract_snapshot(error, optimizer=None):
    """Bind a local module to its diagnostic, without concatenating dump streams."""
    matches = []
    ambiguous = False
    seen_modules = set()
    pending = []
    error.ascend_before_vf = None
    error.ascend_plan_evidence = None
    for field in ("stdout", "stderr"):
        before_vf = []
        previous = None
        raw = getattr(error, field)
        text = _text(raw)
        if re.search(
                r"retrying (?:compilation|with)|compilation then succeeded|fallback with .*mode|fallback with all-op",
                text, re.I):
            ambiguous = True
        headers = list(_HEADER.finditer(text))
        if not headers:
            continue
        keep = [text[:headers[0].start()]]
        for index, header in enumerate(headers):
            stop = headers[index + 1].start() if index + 1 < len(headers) else len(text)
            block = text[header.end():stop]
            end = next(reversed(list(_END.finditer(block))), None)
            if not end:
                ambiguous = True
                keep.append(block)
                continue
            boundary = end.end()
            # MLIR may print location definitions after the closing brace.
            locations = re.match(r'(?:\r?\n(?:#[\w.$-]+\s*=\s*loc\([^\n]*\)|[ \t]*))*(?=\r?\n|$)', block[boundary:])
            if locations:
                boundary += locations.end()
            ir, tail = block[:boundary], block[boundary:]
            keep.append(tail)
            name = header[1]
            if name.startswith("Before ") and "(vf-fusion)" in name:
                before_vf.append(ir.rstrip())
            vf = before_vf[0] if len(before_vf) == 1 else None
            if (previous and name.startswith("After ") and "Failed" in name and "(" + previous[1] + ")" in name
                    and "workspace" not in name.lower()):
                pending.append(previous)
            previous = None
            if name.startswith("Before ") and _PASS.search(name) and "workspace" not in name.lower():
                # Some regbase versions silently retry under another VF mode.
                # Repeated identical local modules cannot identify the attempt.
                if _LOCAL.search(ir):
                    if ir in seen_modules:
                        ambiguous = True
                    seen_modules.add(ir)
                    previous = (ir.rstrip(), _PASS.search(name)[0][1:-1], vf)
                    if parse_ub_overflow(tail):
                        matches.append(previous)
        # Avoid retaining every dump in a wrapped subprocess error.
        clean = "\n".join(keep)
        setattr(error, field, clean.encode() if isinstance(raw, bytes) else clean)
    if ambiguous or len(matches) > 1 or len(pending) > 1 or (pending and matches and pending != matches):
        return None, "ambiguous_attempt"
    if not matches and pending and 0 < error.returncode < 128:
        clean = _text(error.stdout) + "\n" + _text(error.stderr)
        ir, pass_name, _ = pending[0]
        if parse_ub_overflow(clean):
            matches = pending
        elif optimizer:
            error.ascend_plan_evidence = _confirm_failure(optimizer, ir, pass_name, clean)
            if error.ascend_plan_evidence:
                matches = pending
    if not matches:
        return None, "missing_local_snapshot"
    ir, _, error.ascend_before_vf = matches[0]
    return ir, None
