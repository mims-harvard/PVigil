#!/usr/bin/env bash
# Release hygiene. Run before every push: `make check`.
# Checks what actually went wrong historically, not a generic lint.
set -uo pipefail
cd "$(dirname "$0")/.."
fail=0
say() { printf '%-52s %s\n' "$1" "$2"; }
bad() { fail=1; say "$1" "FAIL"; shift; printf '    %s\n' "$@"; }

# The content checks below scan EVERY tracked file. A fixed list of directories
# does not work: a directory added later simply walks past the checks, and they
# all report ok while an unreviewed tree sits beside the package. The list of
# what to scan is the repository itself.
# This file is the one exception: it contains the patterns it searches for,
# so scanning it would report itself. Nothing else is exempt.
mapfile -t TRACKED < <(git ls-files 2>/dev/null | grep -v '^tools/check_release.sh$')
if [ "${#TRACKED[@]}" -eq 0 ]; then
  echo "no tracked files -- run this inside the git work tree"; exit 1
fi

# 1. No machine-specific paths in shipped code.
hits=$(grep -InE '(^|[^A-Za-z0-9_])/(n|scratch|work)/[a-z0-9_]+/|/workspace/' \
        -- "${TRACKED[@]}" 2>/dev/null | grep -v '^scripts/slurm/' || true)
[ -z "$hits" ] && say "no absolute cluster paths (every tracked file)" "ok" \
               || bad "no absolute cluster paths" "$hits"

# 2. No credentials, and no credential FILES.
hits=$(grep -InE 'sk-[A-Za-z0-9]{20,}|AZURE_OPENAI_API_KEY[[:space:]]*=[[:space:]]*[A-Za-z0-9]|Bearer [A-Za-z0-9._-]{20,}' \
        -- "${TRACKED[@]}" 2>/dev/null || true)
[ -z "$hits" ] && say "no inline secrets" "ok" || bad "no inline secrets" "$hits"

hits=$(git ls-files 2>/dev/null | grep -iE '(^|/)\.env$|creds.*\.json|\.pem$|\.key$|id_rsa' || true)
[ -z "$hits" ] && say "no credential files tracked" "ok" || bad "no credential files tracked" "$hits"

# 3. No data, weights or indexes tracked.
hits=$(git ls-files 2>/dev/null | grep -iE '\.(parquet|npy|npz|pkl|faiss|index|sqlite|arrow|h5|safetensors|bin|pt|gpickle)$' || true)
[ -z "$hits" ] && say "no data or weights tracked" "ok" || bad "no data or weights tracked" "$hits"

# 3b. No version-tagged identifiers in names. A working tree names things
#     after the run that produced them; released code must not.
hits=$(grep -InoE '\b(class|def) +[A-Za-z_]*([Vv][0-9]+|_v[0-9]+)[A-Za-z_0-9]*' -- "${TRACKED[@]}" 2>/dev/null || true)
hits="$hits$(grep -IhoE '(getenv|environ\.get)\(\s*"PV[A-Z0-9]*_[A-Z0-9_]+"' -- "${TRACKED[@]}" 2>/dev/null \
    | grep -vE '"(PVIGIL|PVATLAS)_' || true)"
# A tracked file whose own NAME carries a run number is the same failure.
hits="$hits$(git ls-files | grep -E '(^|/)[^/]*(_v[0-9]+|[a-z]v[0-9]+)[^/]*$' || true)"
# ... and so is a comment that names the run it came from. Identifiers were the
# only thing checked here for a while, so a file could be renamed and still
# explain itself in terms of the run numbers in its comments. External API
# versions, the OpenAI-compatible /v1 route and model names are not run numbers.
hits="$hits$(grep -InE '(^|[^A-Za-z0-9_/.])[vV][0-9]+([^A-Za-z0-9_]|$)' -- "${TRACKED[@]}" 2>/dev/null \
    | grep -viE 'services/v[0-9]|/v[0-9]+["/ ]|:[0-9]+/v[0-9]|api_version|openai|qwen|gpt-|gemma|llama|schema_version|pvatlas_evidence_v[0-9]|MiniLM-L6-v2' \
    | grep -vE "d[:=][[:space:]]*['\"][[:space:]]*M" \
    || true)"
hits=$(printf '%s' "$hits" | grep -v '^$' || true)
[ -z "$hits" ] && say "no version-tagged identifiers" "ok" || bad "no version-tagged identifiers" "$hits"

# 3c. No non-English source. Comments only part of the team can read are not
#     documentation, and this is a public repository.
hits=$(grep -InP '[\x{4e00}-\x{9fff}]' -- "${TRACKED[@]}" 2>/dev/null || true)
[ -z "$hits" ] && say "source is English only" "ok" || bad "source is English only" "$hits"

# 4. Everything compiles.
if python3 -m compileall -q src >/dev/null 2>&1; then say "src/ compiles" "ok"
else fail=1; say "src/ compiles" "FAIL"; python3 -m compileall -q src; fi

# 5. Relative imports resolve, and no old flat module names came back.
python3 - <<'PY'
import ast, os, sys
# Loaded at runtime from the optional extension pack through PVIGIL_EXT_DIR,
# inside try/except with a documented fallback. Not importable from here by
# design, so an absolute import of these is correct.
OPTIONAL = {'toolrag', 'drug_name_resolver', 'task_detect'}
# Module names from a private working tree that must not come back as imports.
# The list is deliberately not in this file: naming those modules here would
# publish exactly the names the check exists to keep out. Keep one line per
# name in tools/legacy_names.txt (gitignored); with no such file this check
# still catches dangling and wrongly-absolute imports.
LEGACY = set()
if os.path.isfile('tools/legacy_names.txt'):
    LEGACY = {l.strip() for l in open('tools/legacy_names.txt', encoding='utf-8')
              if l.strip() and not l.startswith('#')}
pkg_modules = {f[:-3] for _d, _s, _f in os.walk('src/pvigil') for f in _f
               if f.endswith('.py') and f != '__init__.py'}
bad = []
for dp, dn, fn in os.walk('src/pvigil'):
    dn[:] = [d for d in dn if d != '__pycache__']
    for f in (x for x in fn if x.endswith('.py')):
        p = os.path.join(dp, f)
        pkg = os.path.relpath(dp, 'src').replace(os.sep, '.')
        for n in ast.walk(ast.parse(open(p, encoding='utf-8').read(), p)):
            if isinstance(n, ast.ImportFrom) and n.level:
                parts = pkg.split('.')
                base = parts[:len(parts) - (n.level - 1)] if n.level > 1 else parts
                t = os.path.join('src', *(base + (n.module.split('.') if n.module else [])))
                if not (os.path.isfile(t + '.py') or os.path.isdir(t)):
                    bad.append(f"{p}:{n.lineno} dangling relative import -> {t}")
            if isinstance(n, (ast.Import, ast.ImportFrom)) and not getattr(n, 'level', 0):
                m = (n.names[0].name if isinstance(n, ast.Import) else (n.module or '')).split('.')[0]
                if m in OPTIONAL:
                    continue
                # A module that exists inside the package must be imported
                # relatively. An absolute import of it only works when that
                # file's own directory happens to be on sys.path, which is true
                # when you run the file as a script and false when it is
                # imported as part of the package.
                if m in pkg_modules:
                    bad.append(f"{p}:{n.lineno} absolute import of a package module: {m}")
                if m in LEGACY:
                    bad.append(f"{p}:{n.lineno} old flat module name: {m}")
print('%-52s %s' % ('imports resolve', 'FAIL' if bad else 'ok'))
for b in bad: print('    ' + b)
sys.exit(1 if bad else 0)
PY
[ $? -ne 0 ] && fail=1

# 6. Configs parse, and every class they name exists in the tree.
python3 - <<'PY'
import sys, yaml, os, re
fail = False
for p in ('configs/agent_loops.yaml','configs/tools.yaml',
          'configs/sft/qwen3_8b.yaml','configs/rl/grpo.yaml'):
    try:
        txt = open(p, encoding='utf-8').read()
        yaml.safe_load(re.sub(r'\$\{[^}]*\}', 'PLACEHOLDER', txt))
    except Exception as e:
        print(f"    {p}: {e}"); fail = True
for p in ('configs/agent_loops.yaml','configs/tools.yaml'):
    for ref in re.findall(r'(?:_target_|class_name):\s*"?([\w.]+)"?', open(p, encoding='utf-8').read()):
        mod = ref.rsplit('.', 1)[0]
        if mod.startswith('pvigil') and not os.path.isfile(os.path.join('src', *mod.split('.')) + '.py'):
            print(f"    {p}: {ref} -> no such module"); fail = True
print('%-52s %s' % ('configs parse and their classes exist', 'FAIL' if fail else 'ok'))
sys.exit(1 if fail else 0)
PY
[ $? -ne 0 ] && fail=1

echo
[ "$fail" -eq 0 ] && echo "release checks passed" || echo "release checks FAILED"
exit "$fail"
