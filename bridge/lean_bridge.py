"""Call a demo's Lean executable from Python.

``LeanProcess("adam", header)`` starts ``lake exe adam`` and sends the header.
Use ``call(xs)`` for each request and ``close()`` when done. Each demo's
``Export.lean`` defines what its numbers mean. The wire format is in ``Bridge.lean``.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Literal, NoReturn

import numpy as np
from numpy.typing import ArrayLike

# Run Lake in the checkout that supplied this module.
ROOT = Path(__file__).resolve().parents[1]

# Keep these in sync with `questionTag` and `resultTag` in Bridge.lean.
QUESTION, RESULT = 0.0, 1.0

# Seconds to wait for Lake and Lean to exit after closing the pipes.
CLOSE_TIMEOUT = 5.0


def _check_proof(lake: str, module: str) -> tuple[bool, str]:
    """Whether ``lake build --quiet --wfail <module>`` succeeds, and Lake's output."""
    build = subprocess.run(
        [lake, "build", "--quiet", "--wfail", module],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    output = "\n".join(
        line for line in build.stdout.strip().splitlines() if not line.startswith("trace:")
    )
    return build.returncode == 0, output


def _message(xs: ArrayLike) -> np.ndarray:
    """Pack a numeric scalar or 1D array as contiguous little-endian float64s."""
    a = np.asarray(xs)
    if a.dtype.kind not in "biuf":
        raise TypeError(f"Lean takes numbers (bool, int or float), not {a.dtype}: {xs!r:.80}")
    if a.ndim > 1:
        raise ValueError(f"Lean takes a list of numbers, not an array of shape {a.shape}")
    return np.ascontiguousarray(a.ravel(), dtype="<f8")


class LeanProcess:
    """Run one Lean session. Only one call can use the pipe at a time.

    ``exe`` names a target in ``lakefile.toml``. The demo reads ``header`` at startup
    without sending a reply, so a rejected header surfaces on the first call or at close.

    If you supply a ``proof`` module, Lake builds it with ``--wfail`` before starting
    the session. Even a ``sorry`` warning fails the check. By default a failure raises
    ``RuntimeError``. Set ``unproved="warn"`` to print a warning and run anyway.
    ``proved`` records the outcome, or ``None`` if you skip the check.
    """

    def __init__(
        self,
        exe: str,
        header: ArrayLike,
        *,
        proof: str | None = None,
        unproved: Literal["raise", "warn"] = "raise",
    ) -> None:
        lake = shutil.which("lake")
        if lake is None:
            raise RuntimeError(
                "`lake`, Lean's build tool, is not on PATH. Install Lean with elan: "
                "https://github.com/leanprover/elan"
            )
        self.proved: bool | None = None
        if proof is not None:
            self.proved, output = _check_proof(lake, proof)
            if not self.proved:
                if unproved == "raise":
                    raise RuntimeError(
                        f"The proof {proof} does not check, so the method that `lake exe {exe}` "
                        f"runs is not verified. `lake build --wfail {proof}` said:\n{output}"
                    )
                if unproved == "warn":
                    first = re.search(r"^(?:warning|error):.*$", output, re.MULTILINE)
                    reason = first.group(0) if first else "the build failed"
                    print(
                        f"WARNING: the method that `lake exe {exe}` runs is NOT verified: "
                        f"the proof {proof} does not check ({reason}).",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    raise AssertionError(unproved)
        header_numbers = _message(header)
        # A file keeps stderr available for errors without filling a pipe.
        self.log = tempfile.TemporaryFile()  # noqa: SIM115
        # Abort on panic so Lean can't return a default value after an error.
        self.proc = subprocess.Popen(
            [lake, "exe", exe],
            cwd=ROOT,
            env=os.environ | {"LEAN_ABORT_ON_PANIC": "1"},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            start_new_session=True,  # Let close() kill Lake and its child together.
        )
        assert isinstance(self.proc.stdin, io.BufferedWriter)
        assert isinstance(self.proc.stdout, io.BufferedReader)
        self.stdin, self.stdout = self.proc.stdin, self.proc.stdout
        self.questions = 0
        self._busy = False
        self._ended = False
        try:
            self._write(header_numbers)
        except BaseException:
            self._end_quietly()
            raise

    def call(
        self, xs: ArrayLike, oracle: Callable[[np.ndarray], ArrayLike] | None = None
    ) -> np.ndarray:
        """Send ``xs`` and return Lean's result. If Lean asks a question, ``oracle``
        answers it. An oracle cannot call back into the same session.
        ``questions`` counts the questions in this call.

        Requests and answers accept bools, ints and floats, up to one dimension.
        An invalid request leaves the session open. If a call fails or is interrupted
        during the exchange, we close the session. Lean could still be waiting for an answer.
        """
        if self._ended:
            raise RuntimeError("this Lean session has ended: start a new LeanProcess")
        if self._busy:
            raise RuntimeError(
                "`call` is already running in this session: an oracle cannot call the session "
                "it answers for, and a session is for one thread at a time"
            )
        request = _message(xs)
        self._busy = True
        self.questions = 0
        try:
            reply = self._exchange(request)
            while reply[0] == QUESTION:
                if oracle is None:
                    raise RuntimeError(
                        "Lean asked a question, but `call` has no oracle to answer it"
                    )
                self.questions += 1
                reply = self._exchange(_message(oracle(reply[1:])))
        except BaseException:
            self._end_quietly()
            raise
        finally:
            self._busy = False
        return reply[1:]

    def close(self) -> None:
        """Close the session and report any Lean error a call hasn't already caught.
        Calling this twice is fine."""
        if self._ended:
            return
        code, killed, output = self._end()
        if code != 0 and not killed:
            raise RuntimeError(
                f"Lean exited with code {code} before the session was closed (Lean does not "
                f"answer the header, so a rejected header shows here). Its output:\n{output}"
            )

    def __enter__(self) -> LeanProcess:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        # Preserve the exception from the with block.
        if exc is None:
            self.close()
        else:
            self._end_quietly()

    def _exchange(self, message: np.ndarray) -> np.ndarray:
        self._write(message)
        return self._read()

    def _write(self, message: np.ndarray) -> None:
        try:
            self.stdin.write(struct.pack("<Q", message.size))
            self.stdin.write(message.data)
            self.stdin.flush()
        except BrokenPipeError:
            self._died()

    def _read(self) -> np.ndarray:
        head = self.stdout.read(16)  # the length and the tag
        if len(head) < 16:
            self._died()
        n, tag = struct.unpack("<Qd", head)
        if n < 1 or tag not in (QUESTION, RESULT):
            _, _, output = self._end()
            raise RuntimeError(
                f"Lean sent {n} numbers tagged {tag}, which is not a message: did something "
                f"print to its standard output from another thread? Its output:\n{output}"
            )
        message = np.empty(n, dtype="<f8")
        message[0] = tag
        if self.stdout.readinto(memoryview(message).cast("B")[8:]) < 8 * (n - 1):
            self._died()
        return message

    def _died(self) -> NoReturn:
        code, _, output = self._end()
        raise RuntimeError(
            f"Lean exited with code {code} (a failed build, a rejected header or request, or "
            f"a panic). Its output:\n{output}"
        )

    def _end_quietly(self) -> None:
        if not self._ended:
            self._end()

    def _end(self) -> tuple[int, bool, str]:
        """Close the pipes and wait up to ``CLOSE_TIMEOUT`` seconds before killing
        the process group. Return the exit code, whether we killed it, and the log.
        """
        self._ended = True
        with contextlib.suppress(BrokenPipeError):
            self.stdin.close()
        # Closing the read end unblocks Lean if it's still writing a reply.
        self.stdout.close()
        killed = False
        try:
            self.proc.wait(timeout=CLOSE_TIMEOUT)
        except subprocess.TimeoutExpired:
            pass
        finally:
            # Also clean up if the wait itself is interrupted.
            if self.proc.poll() is None:
                killed = True
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.seek(0)
        output = self.log.read().decode(errors="replace").strip()
        self.log.close()
        return self.proc.returncode, killed, output
