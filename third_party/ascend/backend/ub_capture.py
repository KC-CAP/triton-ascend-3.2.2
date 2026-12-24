"""Collect one local PlanMemory input in the original A5 compiler process."""
import re
from contextlib import contextmanager
from contextvars import ContextVar

from .ub_recovery import _text, parse_ub_overflow

collecting = ContextVar("ascend_collect_ub", default=False)
_HEADER = re.compile(r"^// -----// IR Dump ([^\n]+)\n", re.M)
_PASS = re.compile(r"\(hivm-plan-memory(?:-regbase)?\)")
_LOCAL = re.compile(r"memref\.alloca?\([^\n]*#hivm\.address_space<ub>")
_END = re.compile(r"^}[ \t]*(?:loc\([^\n]*\))?[ \t]*\r?$", re.M)


@contextmanager
def capture_original(enabled):
    token = collecting.set(enabled)
    try:
        yield
    finally:
        collecting.reset(token)


def capture_command(cmd, help_text):
    """Do not probe pass names by retrying a failed compilation."""
    if any(arg.startswith("--mlir-print-ir-") for arg in cmd):
        return cmd, "external_dump_options"
    flags = ("--mlir-print-ir-before", "--mlir-print-ir-module-scope", "--mlir-disable-threading")
    if any(flag not in help_text for flag in flags):
        return cmd, "unsupported_dump_flags"
    names = re.findall(r"(?<![\w-])(?:--)?(hivm-plan-memory(?:-regbase)?)(?![\w-])", help_text)
    passes = ",".join(sorted(set(names))) or "hivm-plan-memory"
    extra = [
        "--mlir-print-debuginfo"
    ] if "--mlir-print-debuginfo" in help_text and not any(arg.startswith("--mlir-print-debuginfo")
                                                           for arg in cmd) else []
    return [*cmd, flags[0] + "=" + passes, *flags[1:], *extra], None


def extract_snapshot(error):
    """Bind a local module to its diagnostic, without concatenating dump streams."""
    matches = []
    ambiguous = False
    seen_modules = set()
    for field in ("stdout", "stderr"):
        raw = getattr(error, field)
        text = _text(raw)
        if re.search(r"retrying (?:compilation|with)|compilation then succeeded|fallback with all-op", text, re.I):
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
            if name.startswith("Before ") and _PASS.search(name) and "workspace" not in name.lower():
                # Some regbase versions silently retry under another VF mode.
                # Repeated identical local modules cannot identify the attempt.
                if _LOCAL.search(ir):
                    if ir in seen_modules:
                        ambiguous = True
                    seen_modules.add(ir)
                    if parse_ub_overflow(tail):
                        matches.append(ir.rstrip())
        # Avoid retaining every dump in a wrapped subprocess error.
        clean = "\n".join(keep)
        setattr(error, field, clean.encode() if isinstance(raw, bytes) else clean)
    if ambiguous or len(matches) > 1:
        return None, "ambiguous_attempt"
    if not matches:
        return None, "missing_local_snapshot"
    return matches[0], None
