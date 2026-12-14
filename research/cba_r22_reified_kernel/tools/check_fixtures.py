"""Machine check of fixtures/R22_SIDECAR_FIXTURES.json against the registry, the canonical source and the
compiled Lean kernel (read-only).

Usage: python3 -I check_fixtures.py <FIXTURES.json> <ARCHIVE_ROOT> <AXIOM_AUDIT.log> <OUT.json>   (exit 1 on error)

Checks
  * status fields: FORMAL_SPECIFICATION / UNRATIFIED_CANDIDATE, ratified_by = null (no self-ratification)
  * new identifiers: records start with "R22.", vocabulary with "cba.r22."; none collides with a registry id
  * targets: every historical id exists in the registry (append-only: referenced, never redefined)
  * witnesses: (node_id, reference, source_text_sha256) equal the pinned source/verses.jsonl record
  * formulas and contents: well-sorted against registry + declared new vocabulary; no free or shadowed variables;
    speaker/context keys exist with the stated sort
  * Lean: every listed declaration was compiled and axiom-audited; every listed control file exists
"""
import json, os, re, sys

fx_path, root, audit_path, out = sys.argv[1:5]
pkg = os.path.dirname(os.path.dirname(os.path.abspath(fx_path)))
reg = json.load(open(os.path.join(root, 'workspaces', 'r21c', 'REGISTRY.json'), encoding='utf-8'))
P = {p['id']: p['sorts'] for p in reg['predicates']}
K = {c['id']: c['sort'] for c in reg['constants']}
CL = {c['id'] for c in reg['claims']}
V = {}
for line in open(os.path.join(root, 'source', 'verses.jsonl'), encoding='utf-8'):
    r = json.loads(line)
    V[r['node_id']] = r
audited = set(re.findall(r'AXIOMS (\S+) \[', open(audit_path, encoding='utf-8', errors='replace').read()))
SORTS = {'person', 'divineReferent', 'group', 'action', 'event', 'time', 'place', 'context', 'commandment', 'disposition',
         'promise', 'utterance', 'proposition', 'object', 'role', 'covenant', 'obligation', 'intention', 'consequence',
         'quantity', 'relationship', 'genealogy', 'textUnit'}
FORCES = {'report', 'assert', 'question', 'prescribe', 'permit', 'prohibit', 'warn', 'promise', 'predict', 'hypothesize',
          'purpose', 'endorse'}
doc = json.load(open(fx_path, encoding='utf-8'))
errs = []
if doc.get('schema_version') != 'cba.r22.sidecar.v0' or doc.get('scope') != 'RESEARCH_DESIGN_ONLY':
    errs.append('header: schema_version/scope')

newP, newK = {}, {}
for r in doc['records']:
    for v in r.get('new_vocabulary', []):
        if not v['id'].startswith('cba.r22.'):
            errs.append(f"{r['id']}: vocabulary id {v['id']} outside cba.r22.")
        if v['id'] in P or v['id'] in K:
            errs.append(f"{r['id']}: vocabulary id {v['id']} collides with registry")
        if v['kind'] == 'predicate':
            if 'roles' in v and len(v['roles']) != len(v['sorts']):
                errs.append(f"{r['id']}: roles/sorts length for {v['id']}")
            if v['id'] in newP and newP[v['id']] != v['sorts']:
                errs.append(f"{r['id']}: conflicting redeclaration of {v['id']}")
            newP[v['id']] = v['sorts']
        else:
            newK[v['id']] = v['sort']
PP, KK = {**P, **newP}, {**K, **newK}


def term_sort(t, env, where):
    if isinstance(t, str):
        if t not in env:
            errs.append(f'{where}: free variable {t}')
            return None
        return env[t]
    if t.get('const') not in KK:
        errs.append(f"{where}: unknown constant {t.get('const')}")
        return None
    return KK[t['const']]


def formula(f, env, where):
    op = f.get('op')
    if op == 'atom':
        sig = PP.get(f['predicate'])
        if sig is None:
            errs.append(f"{where}: unknown predicate {f['predicate']}"); return
        if len(sig) != len(f['args']):
            errs.append(f"{where}: arity of {f['predicate']}"); return
        for a, s in zip(f['args'], sig):
            got = term_sort(a, env, where)
            if got is not None and got != s:
                errs.append(f"{where}: sort {got} for {s} in {f['predicate']}")
    elif op in ('forall', 'exists'):
        if f['var'] in env: errs.append(f"{where}: shadowed binder {f['var']}")
        if f['sort'] not in SORTS: errs.append(f"{where}: bad sort {f['sort']}")
        formula(f['body'], {**env, f['var']: f['sort']}, where)
    elif op == 'not':
        formula(f['body'], env, where)
    elif op in ('and', 'or', 'implies', 'iff'):
        formula(f['left'], env, where); formula(f['right'], env, where)
    elif op == 'eq':
        a, b = term_sort(f['left'], env, where), term_sort(f['right'], env, where)
        if a is not None and b is not None and a != b: errs.append(f'{where}: eq sorts {a}/{b}')
    else:
        errs.append(f'{where}: bad op {op}')


def key(k, where):
    if KK.get(k['key']) != k['sort']:
        errs.append(f"{where}: key {k['key']} with sort {k['sort']} (registry: {KK.get(k['key'])})")


def content(c, where):
    if 'prop' in c:
        formula(c['prop'], {}, where)
    elif 'act' in c:
        a = c['act']; key(a['speaker'], where); key(a['context'], where)
        if a['force'] not in FORCES: errs.append(f"{where}: force {a['force']}")
        content(a['content'], where)
    else:
        errs.append(f'{where}: content shape')


ids = set()
for r in doc['records']:
    w = r['id']
    if not w.startswith('R22.'): errs.append(f'{w}: id prefix')
    if w in ids or w in CL or w in P or w in K: errs.append(f'{w}: id collision')
    ids.add(w)
    if r.get('authority_class') != 'FORMAL_SPECIFICATION' or r.get('review_status') != 'UNRATIFIED_CANDIDATE':
        errs.append(f'{w}: status fields')
    if r.get('provenance', {}).get('ratified_by', 'x') is not None:
        errs.append(f'{w}: ratified_by must be null')
    for t in r['targets']:
        if t not in CL: errs.append(f'{w}: target {t} not a registry claim')
    if not r['witnesses']: errs.append(f'{w}: no witness')
    for x in r['witnesses']:
        v = V.get(x['node_id'])
        if v is None or v['reference'] != x['reference'] or v['source_text_sha256'] != x['source_text_sha256']:
            errs.append(f"{w}: witness {x.get('reference')} does not match source/verses.jsonl")
    if 'formula' in r: formula(r['formula'], {}, w)
    if 'content' in r: content(r['content'], w)
    for k in ('preferred', 'dispreferred'):
        if k in r: content(r[k], w)
    for k in ('speaker', 'context'):
        if k in r: key(r[k], w)
    cert = r.get('certificate')
    if cert:
        if cert['lean_declaration'] not in audited: errs.append(f"{w}: certificate {cert['lean_declaration']} not compiled")
        for p in cert['premises']:
            if p not in CL and p not in ids and not any(p == q['id'] for q in doc['records']):
                errs.append(f'{w}: certificate premise {p} unknown')
    for part in ('before', 'after', 'controls'):
        for n in r['lean'].get(part, []):
            if n.startswith('Mut'):
                if not os.path.isfile(os.path.join(pkg, 'lean', 'Mutations', n + '.lean')):
                    errs.append(f'{w}: control file {n} missing')
            elif n not in audited:
                errs.append(f'{w}: Lean declaration {n} not found in the axiom audit')

res = {'records': len(doc['records']), 'new_vocabulary': len(newP) + len(newK), 'errors': errs, 'ok': not errs}
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if not errs else 1)
