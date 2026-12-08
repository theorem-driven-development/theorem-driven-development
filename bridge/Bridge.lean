/-!
# Lean's end of the bridge

Python starts `lake exe <name>` and sends a header. The demo's `Export.lean` uses
it to set up the session. Lean then answers requests in order and can keep state
between calls. With `serveAsking`, Lean can ask Python questions during a request.

Each message starts with a `UInt64` length followed by that many float64s, all
little-endian. Python sends plain values. Lean includes a tag as its first value:
`0` for a question, `1` for a result. The header gets no reply.

Closing stdin between requests ends the session. An incomplete or rejected message
ends it with an error on stderr.
-/

namespace Bridge

/-! ## Arithmetic -/

/-- Adam uses these operations on `Float` at runtime and on `ℝ` in its spec. -/
class Elementary (𝕜 : Type) where
  sqrt : 𝕜 → 𝕜
  pow : 𝕜 → Nat → 𝕜

instance : Elementary Float where
  sqrt := Float.sqrt
  -- A float can round a large exponent. For example, 2^53 + 1 becomes 2^53.
  pow b n := Float.pow b n.toFloat

/-- Cast a natural number to the method's scalar type. -/
instance : NatCast Float := ⟨Nat.toFloat⟩

/-! ## Checking requests -/

/-- Fail with the error `msg` unless `ok`. -/
def require (ok : Bool) (msg : String) : IO Unit :=
  unless ok do throw <| IO.userError msg

/-- Read a vector of length `n`. Use `what` to name it in errors. -/
def toVector (what : String) (xs : Array Float) (n : Nat) : IO (Vector Float n) :=
  if h : xs.size = n then return ⟨xs, h⟩
  else throw <| IO.userError s!"{what} must be {n} numbers, not {xs.size}"

/-- Read a whole number in `[least, 2^53)`, where float64 represents every integer exactly. -/
def count (what : String) (x : Float) (least : Nat) : IO Nat := do
  require (x == x.floor && x ≥ least.toFloat && x < 2 ^ 53)
    s!"{what} must be a whole number ≥ {least} and below 2^53, not {x}"
  return x.toUInt64.toNat

/-- Reject NaN and infinities. -/
def requireFinite (what : String) (xs : Array Float) : IO Unit :=
  require (xs.all Float.isFinite) s!"{what} must be finite numbers, not inf or NaN"

/-! ## Reading and writing messages -/

/-- Read up to `n` bytes, stopping early only at EOF. -/
private def readBytes (s : IO.FS.Stream) (n : Nat) : IO ByteArray := do
  let mut buf := ByteArray.emptyWithCapacity n
  while buf.size < n do
    let chunk ← s.read (n - buf.size).toUSize
    if chunk.isEmpty then break
    buf := buf ++ chunk
  return buf

/-- Read eight little-endian bytes starting at `i`. -/
private def getUInt64 (bs : ByteArray) (i : Nat) : UInt64 := Id.run do
  let mut w : UInt64 := 0
  for j in [0:8] do
    w := w ||| (bs.get! (i + j)).toUInt64 <<< (8 * j).toUInt64
  return w

/-- Append `w` as eight little-endian bytes. -/
private def putUInt64 (bs : ByteArray) (w : UInt64) : ByteArray := Id.run do
  let mut out := bs
  for j in [0:8] do
    out := out.push (w >>> (8 * j).toUInt64).toUInt8
  return out

/-- Return `none` only if EOF falls between messages. -/
private def readMessage (s : IO.FS.Stream) : IO (Option (Array Float)) := do
  let len ← readBytes s 8
  if len.isEmpty then return none
  if len.size < 8 then
    throw <| IO.userError "input ended inside a message's length"
  let n := (getUInt64 len 0).toNat
  let body ← readBytes s (8 * n)
  if body.size < 8 * n then
    throw <| IO.userError s!"input ended inside a message of {n} numbers"
  return some <| Array.ofFn fun i : Fin n => Float.ofBits (getUInt64 body (8 * i.val))

private def questionTag : Float := 0

private def resultTag : Float := 1

private def writeMessage (s : IO.FS.Stream) (tag : Float) (xs : Array Float) : IO Unit := do
  let mut out := putUInt64 (ByteArray.emptyWithCapacity (8 * (xs.size + 2))) (xs.size + 1).toUInt64
  out := putUInt64 out tag.toBits
  for x in xs do
    out := putUInt64 out x.toBits
  s.write out
  s.flush

private def ask (input output : IO.FS.Stream) (question : Array Float) : IO (Array Float) := do
  writeMessage output questionTag question
  let some answer ← readMessage input
    | throw <| IO.userError "the input ended while Lean waited for an answer to its question"
  return answer

/-! ## Serving a session -/

/-- `start header` returns the request handler. It can call `ask` any number of
times, one question at a time, on its own thread before returning the result. -/
def serveAsking (start : Array Float →
    IO ((Array Float → IO (Array Float)) → Array Float → IO (Array Float))) : IO UInt32 := do
  let input ← IO.getStdin
  -- Keep stdout for replies. Main-thread prints go to stderr. Worker threads must avoid stdout.
  let output ← IO.setStdout (← IO.getStderr)
  let some header ← readMessage input | return 0
  let answer ← start header
  repeat
    let some request ← readMessage input | break
    writeMessage output resultTag (← answer (ask input output) request)
  return 0

/-- Handle each request with the function returned by `start header`. -/
def serve (start : Array Float → IO (Array Float → IO (Array Float))) : IO UInt32 :=
  serveAsking fun header => do
    let answer ← start header
    return fun _ request => answer request

end Bridge
