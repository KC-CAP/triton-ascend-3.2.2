# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""UB option constraints and compiler-confirmed overflow recovery."""

import itertools
import re
import subprocess

_RECOVERY_OPTIONS = {
    "enable_ubuf_saving": ("--enable-ubuf-saving", True),
    "multibuffer": ("--enable-auto-multi-buffer", False),
}
_ERROR = re.compile(
    r"^(?:loc\([^\r\n]*\):\s*|[\w./+-]+(?::\d+:\d+)?:\s*)?(?:(?:fatal |LLVM )?error:\s*|\[(?:ERROR|FATAL)\]\s*)(.*)$",
    re.I)
# These wrappers accompany a concrete diagnostic. Never infer overflow from a wrapper alone.
_PIPELINE_SUMMARY = re.compile(
    r"Failed to run (?:BiSheng(?:IR|HIR)|BiShengIR regbase|buildFinalHIVMPipelines) pipeline[.!]?", re.I)
_UB_OVERFLOW = re.compile(
    r"ub overflow, requires (\d{1,20}) bits while (\d{1,20}) bits available[.!]?"
    r"(?: \(possible reason: [^\r\n]*\))?", re.I)
_VENDOR_SUCCESS = re.compile(r"^\[NOTE\] (?:Due to [^,\n]+, )?automatically (.*); compilation then succeeded\.$",
                             re.I | re.M)
_VENDOR_CHANGE = re.compile(r"set ([\w-]+) to (true|false)(?: \(due to [^)]+\))?", re.I)


def allocated_ub_bits(stdout):
    """Return the largest per-core PlanMemory allocation, in bits."""
    sizes = re.findall(r"\bAllocated\s+UB\s+size\s*=\s*(\d+)\s*bits\b", stdout)
    if sizes:
        return max(map(int, sizes))
    # Older compilers report the same field without the Allocated prefix.
    match = re.search(r"\bUB\s+size\s*=\s*(\d+)\s*bits\b", stdout)
    return int(match[1]) if match else None


def a2_ub_recovery_options(arch, explicit_options):
    """Limit post-failure compiler retries to the legacy recovery path."""
    if not arch.lower().startswith("ascend910b"):
        return ()
    return adjustable_ub_options(explicit_options)


def adjustable_ub_options(explicit_options):
    """Select mutable options without overriding a launch constraint."""
    locked = set(explicit_options)
    if locked & {
            "num_stages", "multibuffer_mode", "limit_auto_multi_buffer_only_for_local_buffer",
            "limit_auto_multi_buffer_of_local_buffer", "limit_auto_multi_buffer_buffer", "set_workspace_multibuffer"
    }:
        locked.add("multibuffer")
    return tuple(name for name in _RECOVERY_OPTIONS if name not in locked)


def _text(data):
    return data.decode(errors="replace") if isinstance(data, bytes) else (data or "")


def parse_ub_overflow(diagnostics):
    """Return required and available bytes when all concrete errors are UB overflow."""
    evidence = None
    for line in _text(diagnostics).splitlines():
        error = _ERROR.fullmatch(line.strip())
        if error is None or _PIPELINE_SUMMARY.fullmatch(error[1]):
            continue
        overflow = _UB_OVERFLOW.fullmatch(error[1])
        if overflow is None:
            return None
        required, available = map(int, overflow.groups())
        if not required > available > 0:
            return None
        evidence = (required + 7) // 8, available // 8
    return evidence


def _overflow_evidence(error):
    if not 0 < error.returncode < 128:
        return None
    return parse_ub_overflow(_text(error.stdout) + "\n" + _text(error.stderr))


def _vendor_overrides(result):
    diagnostics = _text(result.stdout) + "\n" + _text(result.stderr)
    changes = {}
    for summary in _VENDOR_SUCCESS.findall(diagnostics):
        for option, value in _VENDOR_CHANGE.findall(summary):
            changes[option] = value.lower() == "true"
    return changes


def _recovery_candidates(command, options, help_text):
    if any(arg.startswith("--multibuffer-mode=") for arg in command):
        # The vendor ignores the legacy multibuffer flag when a mode is set.
        options = tuple(name for name in options if name != "multibuffer")
    values = dict(arg.split("=", 1) for arg in command if arg.startswith("--") and "=" in arg)
    changes = []
    for name in options:
        flag, value = _RECOVERY_OPTIONS[name]
        if re.search(rf"^\s*{re.escape(flag)}(?:\s|=|$)", help_text, re.MULTILINE):
            if values.get(flag, "").lower() != str(value).lower():
                changes.append(name)

    for size in range(1, len(changes) + 1):
        for names in itertools.combinations(changes, size):
            selected = {name: _RECOVERY_OPTIONS[name][1] for name in names}
            flags = {_RECOVERY_OPTIONS[name][0]: str(value).lower() for name, value in selected.items()}
            argv = [arg for arg in command if arg.split("=", 1)[0] not in flags]
            argv.extend(f"{flag}={value}" for flag, value in flags.items())
            yield argv, selected


def compile_with_ub_recovery(run, command, *, options, compiler_help, binary, callback, metadata):
    """Run the default command, then try supported options for a confirmed overflow."""
    try:
        result = run(command)
    except subprocess.CalledProcessError as initial:
        overflow = _overflow_evidence(initial)
        if overflow is None or not options:
            raise

        required, capacity = overflow
        attempts = []
        for argv, selected in _recovery_candidates(command, options, compiler_help()):
            binary.unlink(missing_ok=True)
            callback.unlink(missing_ok=True)
            try:
                result = run(argv)
            except subprocess.CalledProcessError as error:
                evidence = _overflow_evidence(error)
                attempts.append({
                    "options": selected, "status": "overflow" if evidence else "compile_error", "required_bytes":
                    evidence[0] if evidence else None
                })
                continue
            if binary.is_file() and binary.stat().st_size > 0:
                vendor_overrides = _vendor_overrides(result)
                if vendor_overrides.get("enable-auto-multi-buffer") is False and "multibuffer" not in options:
                    attempts.append({"options": selected, "status": "vendor_overrode_locked_multibuffer"})
                    continue
                metadata["ub_recovery"] = {
                    "initial_required_bytes": required,
                    "capacity_bytes": capacity,
                    "failed_attempts": attempts,
                    "requested_options": selected,
                    "vendor_overrides": vendor_overrides,
                }
                metadata.update(selected)
                if "enable-auto-multi-buffer" in vendor_overrides:
                    metadata["multibuffer"] = vendor_overrides["enable-auto-multi-buffer"]
                return result
            attempts.append({"options": selected, "status": "missing_binary"})
        initial.ub_recovery_attempts = attempts
        raise
    if vendor_overrides := _vendor_overrides(result):
        metadata["ub_vendor_overrides"] = vendor_overrides
    return result
