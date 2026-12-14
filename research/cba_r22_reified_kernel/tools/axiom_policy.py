"""Check Lean axiom reports against the lineage axiom policy {propext, Quot.sound}.

Usage: python3 -I axiom_policy.py <MIN_ENTRIES> <LOG> [<LOG> ...]
Reads two report formats:
  AXIOMS <name> [a, b]                                      (lean/Audit/AxiomAudit.lean)
  '<name>' depends on axioms: [a, b] | '<name>' does not depend on any axioms   (#print axioms)
Exit 0 iff at least MIN_ENTRIES entries were found and no entry uses an axiom outside the policy.
Prints one summary line. Reads the logs only.
"""
import collections
import re
import sys

POLICY = {'propext', 'Quot.sound'}

minimum = int(sys.argv[1])
entries = []
for path in sys.argv[2:]:
    text = open(path, encoding='utf-8', errors='replace').read()
    for m in re.finditer(r'^AXIOMS (\S+) \[([^\]]*)\]', text, re.M):
        entries.append((m.group(1), {a.strip() for a in m.group(2).split(',') if a.strip()}))
    for m in re.finditer(r"^'([^']+)' depends on axioms: \[([^\]]*)\]", text, re.M):
        entries.append((m.group(1), {a.strip() for a in m.group(2).split(',') if a.strip()}))
    for m in re.finditer(r"^'([^']+)' does not depend on any axioms", text, re.M):
        entries.append((m.group(1), set()))
outside = collections.Counter(a for _, axs in entries for a in axs - POLICY)
ok = len(entries) >= minimum and not outside
print(f"entries={len(entries)} minimum={minimum} outside_policy={dict(outside)} ok={ok}")
sys.exit(0 if ok else 1)
