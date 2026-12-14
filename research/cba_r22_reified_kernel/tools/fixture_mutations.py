"""Negative controls for check_fixtures.py: every mutated copy of the fixture file must be REJECTED.

Usage: python3 -I fixture_mutations.py <FIXTURES.json> <ARCHIVE_ROOT> <AXIOM_AUDIT.log> <WORK_DIR> <OUT.json>
"""
import copy, json, os, subprocess, sys

fx, root, audit, wd, out = sys.argv[1:6]
checker = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'check_fixtures.py')
base = json.load(open(fx, encoding='utf-8'))
os.makedirs(wd, exist_ok=True)


def rec(d, rid):
    return next(r for r in d['records'] if r['id'] == rid)


def m_witness_hash(d):
    w = rec(d, 'R22.GC.16.distinctFeedings')['witnesses'][0]
    w['source_text_sha256'] = w['source_text_sha256'][:-1] + ('0' if w['source_text_sha256'][-1] != '0' else '1')


def m_speaker_sort(d):  # the sort slip that was found and fixed in Fixtures.lean (F8)
    rec(d, 'R22.MAT.9.34.accusationReport')['content']['act']['content']['act']['speaker']['sort'] = 'person'


def m_self_ratified(d):
    rec(d, 'R22.M5.A44A.addresseeExists')['provenance']['ratified_by'] = 'external reviewer'


def m_target_renamed(d):
    rec(d, 'R22.OBA.04.unconditionalPrediction')['targets'] = ['CANON.OBA.04.broughtDownRenamed']


def m_vocab_namespace(d):
    v = rec(d, 'R22.OBA.04.unconditionalPrediction')['new_vocabulary'][0]
    v['id'] = 'cba.oba.v1.concessive_case'


def m_free_variable(d):
    rec(d, 'R22.M5.A44A.addresseeExists')['formula']['body']['args'] = ['b']


def m_lean_name(d):
    rec(d, 'R22.1CO.15.13-17.chain')['lean']['after'][1] = 'CBA.Kernel.Fixtures.cert1Co15_typo'


MUTS = [m_witness_hash, m_speaker_sort, m_self_ratified, m_target_renamed, m_vocab_namespace, m_free_variable, m_lean_name]
res = {}
for m in MUTS:
    d = copy.deepcopy(base); m(d)
    sub = os.path.join(wd, m.__name__); os.makedirs(os.path.join(sub, 'fixtures'), exist_ok=True)
    # keep the package layout so that control-file lookups resolve against the real lean/Mutations directory
    p = os.path.join(sub, 'fixtures', 'R22_SIDECAR_FIXTURES.json')
    json.dump(d, open(p, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    os.makedirs(os.path.join(sub, 'lean'), exist_ok=True)
    link = os.path.join(sub, 'lean', 'Mutations')
    if not os.path.exists(link):
        os.symlink(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(fx))), 'lean', 'Mutations'), link)
    r = subprocess.run([sys.executable, '-I', checker, p, root, audit, os.path.join(sub, 'check.json')],
                       capture_output=True, text=True)
    errs = json.load(open(os.path.join(sub, 'check.json')))['errors'] if os.path.isfile(os.path.join(sub, 'check.json')) else ['no output']
    res[m.__name__] = {'rc': r.returncode, 'rejected': r.returncode != 0, 'first_error': errs[0] if errs else None}
ok = all(v['rejected'] for v in res.values())
json.dump({'ok': ok, 'mutations': res}, open(out, 'w'), indent=1)
print(json.dumps({'ok': ok, 'mutations': res}, indent=1))
sys.exit(0 if ok else 1)
