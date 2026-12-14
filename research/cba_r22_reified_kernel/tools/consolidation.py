"""Mechanical predicate-consolidation candidate finder (no semantic judgement).
Groups predicates by (normalized local name, exact ordered sort signature) across namespaces,
and reports arity variants that differ only by a leading/trailing context argument."""
import json, sys, re, collections
reg = json.load(open(sys.argv[1])); preds = reg['predicates']
use = collections.Counter()
def walk(f):
    if f['op'] == 'atom': use[f['predicate']] += 1
    elif f['op'] in ('forall', 'exists', 'not'): walk(f['body'])
    elif f['op'] in ('and', 'or', 'implies', 'iff'): walk(f['left']); walk(f['right'])
for c in reg['claims']: walk(c['formula'])
def local(pid): return pid.split('.')[-1]
def norm(n): return re.sub(r'[^a-z0-9]', '', re.sub(r'([a-z])([A-Z])', r'\1_\2', n).lower())
g = collections.defaultdict(list)
for p in preds: g[(norm(local(p['id'])), tuple(p['sorts']))].append(p)
groups = [(k, v) for k, v in g.items() if len(v) >= 2 and len({x['id'].rsplit('.', 1)[0] for x in v}) >= 2]
groups.sort(key=lambda kv: -len(kv[1]))
out = {'same_local_name_same_signature_groups': len(groups), 'predicates_in_such_groups': sum(len(v) for _, v in groups)}
print(json.dumps(out))
for (n, s), v in groups[:18]:
    print(f"\n[{n}] {list(s)}  x{len(v)}")
    for p in v[:6]: print(f"   {p['id']}  role={p['semantic_role']} uses={use[p['id']]} :: {p['description'][:110]}")
# context-only arity variants: same normalized name, signatures equal after dropping 'context'
h = collections.defaultdict(list)
for p in preds: h[(norm(local(p['id'])), tuple(x for x in p['sorts'] if x != 'context'))].append(p)
cv = [(k, v) for k, v in h.items() if len({tuple(x['sorts']) for x in v}) >= 2]
print('\ncontext-argument-only signature variants:', len(cv))
for (n, s), v in cv[:8]: print(f"   [{n}] " + ' | '.join(f"{x['id']}{x['sorts']}" for x in v[:4]))
# Normative-force name prefixes vs semantic_role
pref = collections.Counter(); mism = []
for p in preds:
    m = re.match(r'(reported|prescribed|prohibited|permitted|narrated|attributed|stated|in_?analogy|analogy|content|earlier)', local(p['id']), re.I)
    if m:
        pref[(m.group(1).lower(), p['semantic_role'])] += 1
print('\nname-prefix x semantic_role:', sorted(pref.items(), key=lambda kv: -kv[1])[:30])
json.dump({'groups': [{'name': n, 'sorts': list(s), 'members': [dict(id=p['id'], role=p['semantic_role'], uses=use[p['id']], description=p['description']) for p in v]} for (n, s), v in groups]}, open(sys.argv[2], 'w'), indent=1, ensure_ascii=False)
