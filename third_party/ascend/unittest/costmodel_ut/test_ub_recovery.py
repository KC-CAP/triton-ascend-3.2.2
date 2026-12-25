import importlib.util
import subprocess
from pathlib import Path

import pytest

source = Path(__file__).resolve().parents[2] / "backend" / "ub_recovery.py"
spec = importlib.util.spec_from_file_location("ub_recovery_under_test", source)
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)
a2_ub_recovery_options = recovery.a2_ub_recovery_options
compile_with_ub_recovery = recovery.compile_with_ub_recovery
parse_ub_overflow = recovery.parse_ub_overflow

OVERFLOW = b"loc(\"kernel.mlir\":7:1): error: ub overflow, requires 2179072 bits while 1572864 bits available!"
COMMAND = [
    "bishengir-compile", "kernel.mlir", "--target=Ascend910B2", "--enable-auto-multi-buffer=True", "-o", "kernel"
]
COMPILER_HELP = " --enable-ubuf-saving\n --enable-auto-multi-buffer\n"
VENDOR_FALLBACK = (b"[NOTE] Due to Ub overflow, automatically set enable-code-motion to false, "
                   b"set enable-auto-multi-buffer to false; compilation then succeeded.\n")


def test_allocated_ub_bits_uses_largest_scope_not_first_or_sum():
    first = "[AscendNPU IR] Allocated UB size = 196608 bits\n"
    second = "[AscendNPU IR] Allocated UB size = 418048 bits\n"
    for report in (first + second, second + first, first + second + first):
        assert recovery.allocated_ub_bits("Available UB size = 2031616 bits\n" + report) == 418048
    assert recovery.allocated_ub_bits("UB size=0 bits") == 0
    assert recovery.allocated_ub_bits(OVERFLOW.decode()) is None


def test_preserve_explicit_options_and_only_enable_a2_recovery():
    assert a2_ub_recovery_options("Ascend910B2", {}) == ("enable_ubuf_saving", "multibuffer")
    assert a2_ub_recovery_options("Ascend910B2", {"num_stages": 2}) == ("enable_ubuf_saving", )
    assert a2_ub_recovery_options("Ascend910B2", {"multibuffer_mode": (("ub", 4), )}) == ("enable_ubuf_saving", )
    assert a2_ub_recovery_options("Ascend910B2", {"set_workspace_multibuffer": 4}) == ("enable_ubuf_saving", )
    assert a2_ub_recovery_options("Ascend910B2", {"multibuffer": True, "enable_ubuf_saving": False}) == ()
    assert a2_ub_recovery_options("Ascend950PR_9579", {}) == ()
    assert a2_ub_recovery_options("unknown", {}) == ()


def test_overflow_requires_matching_final_error_and_reports_bytes():
    assert parse_ub_overflow(OVERFLOW) == (272384, 196608)
    assert parse_ub_overflow(OVERFLOW + b"\nerror: unrelated lowering failure") is None
    assert parse_ub_overflow(b"warning: UB overflow seen in a previous attempt") is None
    assert parse_ub_overflow(
        b"warning: wrapped message error: ub overflow, requires 10 bits while 8 bits available") is None
    assert parse_ub_overflow(OVERFLOW + b"\n[ERROR] Failed to run BiShengIR pipeline") == (272384, 196608)
    assert parse_ub_overflow(b"error: ub overflow, requires 1572865 bits while 1572864 bits available!") == (196609,
                                                                                                             196608)


def test_regbase_pipeline_summaries_require_a_concrete_ub_error():
    header = 'loc("<kernel.ttadapter.mlir">:2:1): error: Failed to run buildFinalHIVMPipelines pipeline'
    footer = "[ERROR] Failed to run BiShengIR regbase pipeline"
    assert parse_ub_overflow(f"{header}\n{footer}") is None
    for bits, required in ((3167232, 395904), (2111488, 263936)):
        message = (f'loc("<kernel.ttadapter.mlir">:3:3): error: ub overflow, requires {bits} bits '
                   'while 2031616 bits available! (possible reason: tiling basic block is too large or block '
                   'number is more than what user expect due to multi-buffer feature is enabled and some ops '
                   'need extra local buffer.)')
        text = f"{header}\n{message}\n{footer}"
        assert parse_ub_overflow(text) == (required, 253952)
        assert parse_ub_overflow(text + "\nerror: unrelated lowering failure") is None
        assert parse_ub_overflow(text + " due to invalid input") is None
        assert parse_ub_overflow(text.replace("regbase", "unknown")) is None
        assert parse_ub_overflow(text.replace("2031616", "0")) is None


def test_retry_only_after_overflow_and_preserve_output_identity(tmp_path):
    binary = tmp_path / "kernel.o"
    callback = tmp_path / "libkernel.so"
    attempted = []

    def run(argv):
        attempted.append(argv)
        if argv == COMMAND:
            binary.write_bytes(b"stale binary")
            callback.write_bytes(b"stale callback")
            raise subprocess.CalledProcessError(1, argv, stderr=OVERFLOW)
        assert not binary.exists() and not callback.exists()
        binary.write_bytes(b"candidate binary")
        return subprocess.CompletedProcess(argv, 0)

    metadata = {}
    result = compile_with_ub_recovery(
        run,
        COMMAND,
        options=("enable_ubuf_saving", "multibuffer"),
        compiler_help=lambda: COMPILER_HELP,
        binary=binary,
        callback=callback,
        metadata=metadata,
    )
    assert "--enable-ubuf-saving=true" in result.args
    assert "--enable-auto-multi-buffer=True" in result.args
    assert len(attempted) == 2
    assert binary.read_bytes() == b"candidate binary"
    assert metadata["ub_recovery"]["initial_required_bytes"] == 272384
    assert metadata["ub_recovery"]["capacity_bytes"] == 196608
    assert metadata["ub_recovery"]["requested_options"] == {"enable_ubuf_saving": True}


@pytest.mark.parametrize("returncode,stdout,stderr,expected_calls", [
    (1, b"", b"error: invalid layout", 1),
    (1, b"LLVM ERROR: internal compiler failure", OVERFLOW, 1),
    (1, b"", OVERFLOW + b"\n[ERROR] Unrelated linker failure", 1),
    (-6, b"", OVERFLOW, 1),
    (134, b"", OVERFLOW, 1),
    (1, b"warning: ordinary compiler warning", OVERFLOW, 2),
])
def test_failures_preserve_initial_error(returncode, stdout, stderr, expected_calls, tmp_path):
    calls = []
    binary = tmp_path / "kernel.o"
    first = subprocess.CalledProcessError(returncode, COMMAND, output=stdout, stderr=stderr)

    def run(argv):
        calls.append(argv)
        if len(calls) == 1:
            raise first
        # A zero exit with an empty output cannot recover the original failure.
        binary.touch()
        return subprocess.CompletedProcess(argv, 0)

    with pytest.raises(subprocess.CalledProcessError) as caught:
        compile_with_ub_recovery(
            run,
            COMMAND,
            options=("multibuffer", ),
            compiler_help=lambda: COMPILER_HELP,
            binary=binary,
            callback=tmp_path / "libkernel.so",
            metadata={},
        )
    assert caught.value is first
    assert len(calls) == expected_calls
    if expected_calls > 1:
        assert first.ub_recovery_attempts == [{"options": {"multibuffer": False}, "status": "missing_binary"}]


@pytest.mark.parametrize("options", [("enable_ubuf_saving", ), ("enable_ubuf_saving", "multibuffer")])
def test_vendor_fallback_is_recorded_and_cannot_override_locked_multibuffer(tmp_path, options):
    binary = tmp_path / "kernel.o"
    metadata = {"multibuffer": True}

    def run(argv):
        if argv == COMMAND:
            raise subprocess.CalledProcessError(1, argv, stderr=OVERFLOW)
        binary.write_bytes(b"candidate binary")
        return subprocess.CompletedProcess(argv, 0, stdout=VENDOR_FALLBACK)

    def compile_case():
        return compile_with_ub_recovery(run, COMMAND, options=options, compiler_help=lambda: COMPILER_HELP,
                                        binary=binary, callback=tmp_path / "libkernel.so", metadata=metadata)

    if "multibuffer" in options:
        assert compile_case().returncode == 0
        assert metadata["multibuffer"] is False
        assert metadata["ub_recovery"]["vendor_overrides"] == {
            "enable-code-motion": False, "enable-auto-multi-buffer": False
        }
    else:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            compile_case()
        assert metadata == {"multibuffer": True}
        assert caught.value.ub_recovery_attempts[0]["status"] == "vendor_overrode_locked_multibuffer"
