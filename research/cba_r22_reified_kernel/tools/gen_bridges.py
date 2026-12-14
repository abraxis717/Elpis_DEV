"""Generate Lean translation-validation bridges for historical CBA claim declarations.

Usage: python3 -I gen_bridges.py REGISTRY.json LINEAGE_SRC_DIR OUT_DIR [--ids REGEX] [--chunk N] [--prefix NAME]

For each registry claim whose historical declaration exists in LINEAGE_SRC_DIR, emit
  * raw_<n> : RFormula   (one-to-one transcription of the JSON formula object)
  * sig_<n> : Sig        (exactly the registry signature rows the formula uses)
  * validated_<n>        (Validated I (under_<n> D I) "<id>" sig_<n> raw_<n>, by rfl/Iff.rfl)
The transcription is the only trusted step: it is purely syntactic (no semantics).
"""
import hashlib, json, os, re, sys

def lstr(s):
    return '"' + s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\t', '\\t') + '"'

def lname(k):
    return 'C_' + re.sub('[^A-Za-z0-9_]', '_', k) + '_' + hashlib.sha256(k.encode()).hexdigest()[:10]

def term(t):
    return f'.var {lstr(t)}' if isinstance(t, str) else f'.const {lstr(t["const"])}'

def form(f):
    op = f['op']
    if op == 'atom':
        return f'(.atom {lstr(f["predicate"])} [{", ".join(term(a) for a in f["args"])}])'
    if op in ('forall', 'exists'):
        return f'(.{"all" if op == "forall" else "ex"} {lstr(f["var"])} .{f["sort"]} {form(f["body"])})'
    if op == 'not':
        return f'(.not {form(f["body"])})'
    if op == 'eq':
        return f'(.eq ({term(f["left"])}) ({term(f["right"])}))'
    return f'(.{ {"and": "and", "or": "or", "implies": "imp", "iff": "iff"}[op]} {form(f["left"])} {form(f["right"])})'

def used(f, ps, cs):
    op = f['op']
    if op == 'atom':
        ps.append(f['predicate'])
        for a in f['args']:
            if not isinstance(a, str): cs.append(a['const'])
    elif op in ('forall', 'exists', 'not'): used(f['body'], ps, cs)
    elif op == 'eq':
        for t in (f['left'], f['right']):
            if not isinstance(t, str): cs.append(t['const'])
    else: used(f['left'], ps, cs); used(f['right'], ps, cs)

def main():
    reg_p, src, out = sys.argv[1:4]
    args = sys.argv[4:]
    ids = re.compile(args[args.index('--ids') + 1]) if '--ids' in args else None
    chunk = int(args[args.index('--chunk') + 1]) if '--chunk' in args else 200
    prefix = args[args.index('--prefix') + 1] if '--prefix' in args else 'Part'
    reg = json.load(open(reg_p, encoding='utf-8'))
    preds = {p['id']: p for p in reg['predicates']}
    consts = {c['id']: c for c in reg['constants']}
    where = {}
    for fn in sorted(os.listdir(src)):
        if fn.endswith('.lean'):
            for m in re.finditer(r'^def under_(C_\w+) ', open(os.path.join(src, fn), encoding='utf-8').read(), re.M):
                where.setdefault(m.group(1), []).append(fn[:-5])
    rows, missing = [], []
    for c in reg['claims']:
        if ids and not ids.search(c['id']): continue
        n = lname(c['id'])
        if n not in where: missing.append(c['id']); continue
        assert len(where[n]) == 1, (c['id'], where[n])
        rows.append((c, n, where[n][0]))
    os.makedirs(os.path.join(out, 'CBAKernel', 'Bridges'), exist_ok=True)
    parts = []
    for i in range(0, len(rows), chunk):
        part = rows[i:i + chunk]; name = f'{prefix}{i // chunk + 1:04d}'; parts.append(name)
        mods = sorted({m for _, _, m in part})
        L = [f'import {m}' for m in mods] + ['import CBAKernel.Bridge', '', f'namespace CBA.Kernel.Bridges.{name}',
             'open CBA.Framework CBA.Kernel', '']
        for c, n, m in part:
            ps, cs = [], []; used(c['formula'], ps, cs)
            ps = list(dict.fromkeys(ps)); cs = list(dict.fromkeys(cs))
            sp = ', '.join(f'({lstr(p)}, [{", ".join("." + s for s in preds[p]["sorts"])}])' for p in ps)
            sc = ', '.join(f'({lstr(k)}, .{consts[k]["sort"]})' for k in cs)
            L += [f'def raw_{n} : RFormula :=', f'  {form(c["formula"])}',
                  f'def sig_{n} : Sig := ⟨[{sp}], [{sc}]⟩',
                  f'theorem validated_{n} (D : Domain) (I : Interpretation D) :',
                  f'    Validated I (CBA.Generated.{m}.under_{n} D I) {lstr(c["id"])} sig_{n} raw_{n} :=',
                  '  ⟨rfl, _, rfl, Iff.rfl⟩', '']
        L += [f'end CBA.Kernel.Bridges.{name}', '']
        L += [f'#print axioms CBA.Kernel.Bridges.{name}.validated_{n}' for _, n, _ in part]
        open(os.path.join(out, 'CBAKernel', 'Bridges', name + '.lean'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    json.dump({'claims_selected': len(rows) + len(missing), 'bridged': len(rows), 'missing_declaration': missing,
               'parts': parts, 'modules': sorted({m for _, _, m in rows})},
              open(os.path.join(out, 'CBAKernel', 'Bridges', prefix + '_INDEX.json'), 'w'), indent=1)
    print(json.dumps({'bridged': len(rows), 'missing': len(missing), 'parts': len(parts)}))

main()
