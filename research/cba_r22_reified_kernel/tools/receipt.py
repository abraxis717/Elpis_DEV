"""Assemble BUILD_RECEIPT.json from the logs written by build_all.sh (reads WORK_DIR only).

Usage: python3 -I receipt.py <WORK_DIR> <PACKAGE_ROOT> <ARCHIVE_ROOT> <EXIT_CODE>   (JSON on stdout)
"""
import collections, datetime, hashlib, json, os, re, subprocess, sys

wd, pkg, archive, code = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
J = os.path.join


def rd(p):
    try:
        return open(p, encoding='utf-8', errors='replace').read()
    except FileNotFoundError:
        return None


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def axiom_lines(text):
    """'X' depends on axioms: [a, b]  |  'X' does not depend on any axioms"""
    sets = collections.Counter()
    for m in re.finditer(r"depends on axioms: \[([^\]]*)\]", text or ''):
        sets[', '.join(sorted(x.strip() for x in m.group(1).split(',') if x.strip()))] += 1
    sets['(none)'] += len(re.findall(r'does not depend on any axioms', text or ''))
    if not sets['(none)']:
        del sets['(none)']
    return sets


def strip_comments(src):
    src = re.sub(r'/-.*?-/', ' ', src, flags=re.S)
    return re.sub(r'--[^\n]*', ' ', src)


lean = os.environ.get('LEAN', '')
rec = collections.OrderedDict()
rec['status'] = 'PASS' if code == 0 else 'HOLD'
rec['exit_code'] = code
rec['generated_utc'] = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
rec['scope'] = ('RESEARCH_DESIGN_ONLY. All sidecar formulas are FORMAL_SPECIFICATION / UNRATIFIED_CANDIDATE; '
                'nothing here ratifies, applies or enforces an interpretation.')
rec['command'] = 'tools/build_all.sh <ARCHIVE_ROOT> <WORK_DIR>'
try:
    ver = subprocess.run([lean, '--version'], capture_output=True, text=True, timeout=60).stdout.strip()
except Exception as e:  # noqa: BLE001
    ver = f'unavailable: {e}'
rec['toolchain'] = {'lean_version': ver, 'lean_sha256': sha(lean) if os.path.isfile(lean) else None,
                    'python': sys.version.split()[0]}

pins = rd(J(wd, 'data', 'PIN_CHECK.json'))
if pins:
    p = json.loads(pins)
    rec['integrity'] = {'ok': p['ok'], 'export_members_checked': p['export_members_checked'],
                        'export_members_bad': len(p['export_members_bad']),
                        'pins': {k: v['ok'] for k, v in p['pins'].items()}, 'lean_binary_matches_LEANHASH': p['lean']['ok']}

st = rd(J(wd, 'lineage', 'log', 'STATUS'))
if st:
    pos = re.findall(r'^([A-Za-z0-9]+) rc=(\d+)', st, re.M)
    neg = re.findall(r'^NEG ([A-Za-z0-9]+) rc=(\d+)', st, re.M)
    logs = ''.join(rd(J(wd, 'lineage', 'log', f)) or '' for f in sorted(os.listdir(J(wd, 'lineage', 'log'))) if f.endswith('.log'))
    ax = axiom_lines(logs)
    rec['lineage'] = {'modules_compiled_ok': sum(rc == '0' for _, rc in pos), 'modules_failed': [m for m, rc in pos if rc != '0'],
                      'negative_controls_failing_as_required': sum(rc != '0' for _, rc in neg),
                      'negative_controls_unexpectedly_compiling': [m for m, rc in neg if rc == '0'],
                      'print_axioms_entries': sum(ax.values()), 'axiom_sets': dict(ax)}

ks = rd(J(wd, 'logs', 'KERNEL_STATUS'))
if ks:
    mods = re.findall(r'^(\S+) rc=(\d+) secs=(\d+)', ks, re.M)
    warn = {m: len(re.findall(r': warning:', rd(J(wd, 'logs', f"kernel_{m.replace('/', '_')}.log")) or '')) for m, _, _ in mods}
    rec['kernel'] = {'modules': {m: {'rc': int(rc), 'secs': int(s), 'warnings': warn[m]} for m, rc, s in mods}}
    srcs = {}
    for root, _, files in os.walk(J(pkg, 'lean')):
        for f in files:
            if f.endswith('.lean'):
                t = strip_comments(rd(J(root, f)))
                srcs[os.path.relpath(J(root, f), pkg)] = {
                    'sorry': len(re.findall(r'\bsorry\b', t)), 'admit': len(re.findall(r'\badmit\b', t)),
                    'axiom_decl': len(re.findall(r'^\s*(?:private\s+|protected\s+)?axiom\b', t, re.M))}
    rec['kernel']['source_scan_outside_comments'] = {
        'files': len(srcs), 'sorry': sum(v['sorry'] for v in srcs.values()),
        'admit': sum(v['admit'] for v in srcs.values()), 'axiom_declarations': sum(v['axiom_decl'] for v in srcs.values())}

det = rd(J(wd, 'logs', 'SAMPLE_DETERMINISM'))
if det:
    rec['fixture_bridge_determinism'] = det.strip()

bs = rd(J(wd, 'logs', 'bridges', 'STATUS'))
if bs:
    parts = re.findall(r'^(Part\d+) rc=(\d+) secs=(\d+) validated=(\d+)', bs, re.M)
    idx = json.loads(rd(J(wd, 'gen', 'CBAKernel', 'Bridges', 'Part_INDEX.json')))
    logs = ''.join(rd(J(wd, 'logs', 'bridges', f'{p}.log')) or '' for p, *_ in parts)
    ax = axiom_lines(logs)
    gen = ''.join(rd(J(wd, 'gen', 'CBAKernel', 'Bridges', f'{p}.lean')) or '' for p, *_ in parts)
    rec['corpus_bridges'] = {
        'registry_claims': idx['claims_selected'], 'claims_with_historical_declaration': idx['bridged'],
        'claims_without_declaration_in_export': len(idx['missing_declaration']),
        'missing_declaration_prefixes': sorted({m.split('.')[0] for m in idx['missing_declaration']}),
        'validated_theorems_generated': len(re.findall(r'^theorem validated_', gen, re.M)),
        'parts': len(parts), 'parts_ok': sum(rc == '0' for _, rc, _, _ in parts),
        'validated_theorems_checked': sum(int(v) for *_, v in parts), 'error_lines': len(re.findall(r': error', logs)),
        'axiom_sets': dict(ax), 'wall_secs_per_part': {p: int(s) for p, _, s, _ in parts},
        'generated_part_sha256': {p: sha(J(wd, 'gen', 'CBAKernel', 'Bridges', f'{p}.lean')) for p, *_ in parts}}

mu = rd(J(wd, 'logs', 'MUTATIONS'))
if mu:
    rows = re.findall(r'^(\S+) rc=(\d+) :: (.*)$', mu, re.M)
    rec['mutation_controls'] = {'total': len(rows), 'failing_as_required': sum(rc != '0' for _, rc, _ in rows),
                                'results': {n: {'rc': int(rc), 'first_error': e} for n, rc, e in rows}}

au = rd(J(wd, 'logs', 'AXIOM_AUDIT.log'))
if au:
    rows = re.findall(r'AXIOMS (\S+) \[([^\]]*)\]', au)
    hist = collections.Counter(', '.join(sorted(x.strip() for x in a.split(',') if x.strip())) or '(none)' for _, a in rows)
    allax = sorted({x.strip() for _, a in rows for x in a.split(',') if x.strip()})
    rec['kernel_axiom_audit'] = {'declarations': len(rows), 'axiom_sets': dict(hist), 'axioms_used': allax,
                                 'forbidden_present': [a for a in allax if a in ('sorryAx', 'Classical.choice')],
                                 'outside_policy': [a for a in allax if a not in ('propext', 'Quot.sound')]}

pol = {n: (rd(J(wd, 'logs', f)) or '').strip() for n, f in (('lineage', 'LINEAGE_AXIOM_POLICY'),
       ('corpus_bridges', 'BRIDGE_AXIOM_POLICY'), ('kernel', 'KERNEL_AXIOM_POLICY'))}
rec['axiom_policy'] = {'allowed': ['propext', 'Quot.sound'], 'checks': {n: v for n, v in pol.items() if v}}

fx = rd(J(wd, 'data', 'FIXTURE_CHECK.json'))
if fx:
    rec['fixture_file_check'] = json.loads(fx)
fm = rd(J(wd, 'data', 'FIXTURE_MUTATIONS.json'))
if fm:
    fmj = json.loads(fm)
    rec['fixture_file_mutation_controls'] = {'ok': fmj['ok'], 'total': len(fmj['mutations']),
                                             'rejected': sum(v['rejected'] for v in fmj['mutations'].values()),
                                             'first_errors': {k: v['first_error'] for k, v in fmj['mutations'].items()}}

data = {}
for f in sorted(os.listdir(J(wd, 'data'))):
    if f.endswith('.json') and f != 'BUILD_RECEIPT.json':
        data[f] = sha(J(wd, 'data', f))
rec['data_outputs_sha256'] = data
inputs = {}
for sub in ('lean', 'tools', 'fixtures', 'schemas'):
    for root, _, files in os.walk(J(pkg, sub)):
        for f in sorted(files):
            if '__pycache__' not in root:
                inputs[os.path.relpath(J(root, f), pkg)] = sha(J(root, f))
rec['package_inputs_sha256'] = dict(sorted(inputs.items()))
print(json.dumps(rec, indent=1, ensure_ascii=False))
