"""Find event-sorted (and other) constants whose single key is used by claims witnessed in different
verses/episodes, and show the exact atoms. Mechanical; does not judge whether the reuse is intended."""
import json, sys, collections
reg = json.load(open(sys.argv[1])); consts = {c['id']: c for c in reg['constants']}
sorts = set(sys.argv[2].split(',')) if len(sys.argv) > 2 else {'event'}
uses = collections.defaultdict(list)
def walk(f, cid, refs):
    if f['op'] == 'atom':
        for i, t in enumerate(f['args']):
            if not isinstance(t, str): uses[t['const']].append((cid, refs, f['predicate'].split('.')[-1], i, [a if isinstance(a, str) else a['const'].split('.')[-1] for a in f['args']]))
    if f['op'] in ('forall', 'exists', 'not'): walk(f['body'], cid, refs)
    elif f['op'] in ('and', 'or', 'implies', 'iff'): walk(f['left'], cid, refs); walk(f['right'], cid, refs)
for c in reg['claims']: walk(c['formula'], c['id'], tuple(sorted({w['reference'] for w in c['witnesses']})))
rows = []
for k, us in uses.items():
    if consts[k]['sort'] not in sorts: continue
    claims = {u[0] for u in us}; refsets = {u[1] for u in us}
    chapters = {r.rsplit(':', 1)[0] for rs in refsets for r in rs}
    if len(claims) >= 2 and len(refsets) >= 2:
        rows.append((k, consts[k]['description'], sorted(claims), sorted(chapters), us))
rows.sort(key=lambda r: -len(r[2]))
out = {'event_keys_shared_across_distinct_witness_sets': len(rows), 'rows': [dict(constant=r[0], description=r[1], claims=r[2], chapters=r[3]) for r in rows]}
json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else '/dev/null', 'w'), indent=1, ensure_ascii=False)
print('constants of sort', sorts, 'shared by >=2 claims with distinct witness sets:', len(rows))
for k, desc, cl, ch, us in rows[:14]:
    print(f"\n{k}  [{desc[:90]}]  chapters={ch}")
    for u in us[:7]: print(f"   {u[0].split('.')[-3:]} {','.join(u[1])}: {u[2]}({', '.join(u[4])})")
