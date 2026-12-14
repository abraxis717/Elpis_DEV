"""Integrity gate for the read-only R21c export (no file is modified).

Usage: python3 -I verify_pins.py <ARCHIVE_ROOT> <LEAN_BINARY> <OUT.json>

Checks, and exits 1 on any failure:
  1. every member listed in EXPORT_INDEX.json exists and has the listed sha256;
  2. the seven R21c pins of the assignment;
  3. the Lean 4.36.0 binary against LEANHASH as pinned in workspaces/base/framework.py.
"""
import hashlib, json, os, re, sys

root, lean, out = sys.argv[1:4]

PINS = {
    'MANIFEST_SHA256': ('workspaces/r21c/MANIFEST.json',
                        '280af8899845d7be095e18a208089f0f6f56617af5d49f8cab0b4b65bd9b4d05'),
    'REGISTRY_SHA256': ('workspaces/r21c/REGISTRY.json',
                        '9ff29262b9a04afa07319ceb0990df5ce2a5b4f99c8ac84f30261cf88774f246'),
    'R20_TO_CONTINUATION_DELTA_SHA256': ('workspaces/r21c/R20_TO_CONTINUATION_DELTA.json',
                                         '67dfa49076da429a0ddc223c98854e78e4865317d729c3e30897b04dec252aa0'),
    'CANONICAL_SOURCE_SHA256': ('source/verses.jsonl',
                                'd672e208f819e63c0a481d458971a819ef49da69240d670bb7ecde80bad4b598'),
    'FRAMEWORK_COMPILER_SHA256': ('workspaces/base/framework.py',
                                  '1b6b2410f1ee6ad7f09cbebd43b5e081028e2ab764c1b6fcc03e98cf27079fce'),
    'AUTHORIZATION_SHA256': ('workspaces/foundation_R1/FOUNDER_AUTHORIZATION.json',
                             '35a4b45712ae97453a796b94d005e2f7510e8da1bcfa92cca08ab25389525d5f'),
    'GOVERNANCE_DISPOSITION_SHA256': ('governance/ANTI_ROBO_JESUS_ISOLATION_DISPOSITION_v1.0.md',
                                      '8b666b7648150221db6b1afc4e031d34c6fbdc5d4af9e90d0bce0d960656d1e7'),
}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


res = {'export_members_checked': 0, 'export_members_bad': [], 'pins': {}, 'lean': {}}
idx = json.load(open(os.path.join(root, 'EXPORT_INDEX.json')))
for path, info in idx['members'].items():
    p = os.path.join(root, path)
    exp = info.get('sha256') if isinstance(info, dict) else info
    if not os.path.isfile(p):
        res['export_members_bad'].append([path, 'MISSING'])
        continue
    res['export_members_checked'] += 1
    if sha(p) != exp:
        res['export_members_bad'].append([path, 'MISMATCH'])

for name, (rel, exp) in PINS.items():
    got = sha(os.path.join(root, rel))
    res['pins'][name] = {'path': rel, 'expected': exp, 'actual': got, 'ok': got == exp}

fw = open(os.path.join(root, 'workspaces/base/framework.py'), encoding='utf-8').read()
m = re.search(r"LEANHASH='([0-9a-f]{64})'", fw)
leanhash = m.group(1) if m else None
got = sha(lean)
res['lean'] = {'binary': lean, 'expected_LEANHASH': leanhash, 'actual': got, 'ok': got == leanhash}

ok = (not res['export_members_bad']) and all(v['ok'] for v in res['pins'].values()) and res['lean']['ok']
res['ok'] = ok
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps({'ok': ok, 'members_checked': res['export_members_checked'],
                  'members_bad': len(res['export_members_bad']),
                  'pins_ok': sum(v['ok'] for v in res['pins'].values()), 'lean_ok': res['lean']['ok']}))
sys.exit(0 if ok else 1)
