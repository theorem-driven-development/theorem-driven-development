#!/usr/bin/env bash
# Check one finished demo in the working tree. BASE names the starting revision.
set -euo pipefail
fail() { echo "FAIL: $*" >&2; exit 1; }
[[ $# == 1 && $1 =~ ^[a-z][a-z0-9_]*$ ]] || fail "usage: bash check.sh <demo>"
cd "$(dirname "$0")"
root=$PWD
demo=$1
dir=demos/$demo
methods=$dir/algorithm/Methods.lean
proof=$dir/proofs/Proof.lean
notebook=$dir/experiment.ipynb
base=${BASE:-main}
[[ -f $proof && -f $methods ]] || fail "$dir has no research task to check"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "Checking which files changed since $base"
git diff --no-renames --name-only -z "$base" -- > "$tmp/paths"
git ls-files --others --exclude-standard -z >> "$tmp/paths"
git ls-files --others -z -- ':(icase)bridge/*.lean' 'demos/*.lean' >> "$tmp/paths"
while IFS= read -r -d '' path; do
  case "$path" in
    "$methods"|"$dir"/proofs/*.lean) ;;
    "$notebook")
      git show "$base:$notebook" > "$tmp/base.ipynb"
      .venv/bin/python - "$tmp/base.ipynb" "$notebook" <<'PY'
import json
import sys

def fixed_parts(path):
    with open(path, encoding="utf-8") as file:
        notebook = json.load(file)
    notebook["metadata"].pop("language_info", None)
    for cell in notebook["cells"]:
        cell.pop("outputs", None)
        cell.pop("execution_count", None)
        cell["metadata"].pop("execution", None)
        cell["source"] = "" if cell["id"] == "method" else "".join(cell["source"])
    return notebook

if fixed_parts(sys.argv[1]) != fixed_parts(sys.argv[2]):
    sys.exit("FAIL: notebook changes outside the method cell")
PY
      ;;
    *) fail "unexpected change: $path" ;;
  esac
done < "$tmp/paths"

echo "Checking Lean sources"
proofs=()
modules=()
while IFS= read -r -d '' file; do
  proofs+=("$file")
  module=${file%.lean}
  modules+=("${module//\//.}")
done < <(find "$dir/proofs" -name '*.lean' -type f -print0)
both='sorry|sorryAx|admit|axiom|native_decide|#eval|run_cmd|run_elab|run_meta|run_tac|macro|macro_rules|syntax|elab|elab_rules|initialize|builtin_initialize|implemented_by|extern|unsafe'
method_only='instance|attribute|notation|infix|infixl|infixr|prefix|postfix|partial|opaque'
forbidden() { grep -nE "(^|[^[:alnum:]_])($1)([^[:alnum:]_]|$)" "${@:2}"; }
if forbidden "$both" "$methods" "${proofs[@]}" ||
   grep -nF -e 'debug.skipKernelTC' -e '@[init' "$methods" "${proofs[@]}" ||
   forbidden "$method_only" "$methods" || grep -nF '@[' "$methods"; then
  fail "forbidden construct in the method or proof"
fi
imports=$(awk '$1 == "import" { $1=$1; print }' "$methods")
[[ $imports == "import Bridge" ]] || fail "$methods may import only Bridge"

echo "Building $demo and its proofs from the working tree"
[[ -d .lake/packages ]] || fail "run lake exe cache get first"
cp lakefile.toml lake-manifest.json lean-toolchain "$tmp/"
mkdir "$tmp/.lake"
ln -s "$root/.lake/packages" "$tmp/.lake/packages"
ln -s "$root/bridge" "$tmp/bridge"
ln -s "$root/demos" "$tmp/demos"
ns=$(awk '$1 == "namespace" {print $2; exit}' "$dir/Spec.lean")
[[ -n $ns ]] || fail "no namespace in $dir/Spec.lean"
cd "$tmp"
lake build --quiet --wfail "$demo" "${modules[@]}"

echo "Checking that $ns.proof proves $ns.Spec with only the standard axioms"
cat > Check.lean <<EOF
import Lean
import demos.$demo.Spec
import demos.$demo.proofs.Proof
open Lean Elab Command

#eval show CommandElabM Unit from do
  let env ← getEnv
  let some idx := env.getModuleIdxFor? "$ns.Spec".toName
    | throwError "missing $ns.Spec"
  unless env.header.moduleNames[idx.toNat]! == "demos.$demo.Spec".toName do
    throwError "$ns.Spec must be declared in the demo's Spec.lean"
  let some (.thmInfo thm) := env.find? "$ns.proof".toName
    | throwError "missing theorem $ns.proof"
  unless thm.type == mkConst "$ns.Spec".toName do
    throwError "$ns.proof does not prove $ns.Spec"
  let axioms ← collectAxioms thm.name
  let allowed := ["propext", "Classical.choice", "Quot.sound"].map String.toName
  let extra := axioms.filter (!allowed.contains ·)
  unless extra.isEmpty do
    throwError "$ns.proof uses additional axioms: {extra}"
EOF
lake env lean Check.lean
echo "Passed. Review the method changes and run the demo's experiment."
