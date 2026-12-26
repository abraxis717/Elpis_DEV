"""Machine-readable parameter, buffer and state ownership inventory."""
from __future__ import annotations

from collections import defaultdict

# top-level child -> (component, role, execution dependencies)
COMPONENTS = {
    'core': ('OODA core', 'ERSA orientation, APRA decide, correction, tied Decode (qualified lineage)',
             ['bytes', 'recurrent ERSA state']),
    'harp': ('HARP Observe', 'resident page encoder, query and evidence projections',
             ['orientation h', 'resident pages']),
    'geometry': ('Sophontic conditioning', 'protected replacement on the ERSA state',
                 ['published temporal signal (optional)', 'ERSA state']),
    'evidence': ('APRA evidence recurrence', 'HQR hops over exact resident bytes with learned address proposals',
                 ['orientation h', 'byte archive', 'trigram index', 'core byte table']),
    'lexical': ('n-gram / PLE', 'hashed n-gram rows fused into the ERSA input', ['byte ids', 'n-gram history']),
    'experts': ('expert substrate', 'bounded residual routed experts at declared sites', ['site latent']),
    'relational': ('relational substrate', 'faculty-specific interfaces, expert banks and destination routers',
                   ['orientation h', 'retrieval results', 'refinement corrections', 'published register']),
}

# Path prefixes with more specific roles.
ROLES = {
    'core.backbone.embed': 'byte table; tied by Decode, HARP byte-code derivation excluded, evidence byte view',
    'core.backbone.blocks': 'ERSA block (partitioned keys, chunked recurrence) and channel Dense',
    'core.backbone.writer': 'context writer (unused by the byte path; frozen auxiliary by lineage)',
    'core.backbone.qatt': 'context attention (unused by the byte path; frozen auxiliary by lineage)',
    'core.backbone.query': 'evidence query conditioning',
    'core.backbone.apra': 'APRA first hop (also reused by anchored refinement)',
    'core.backbone.substrate': 'Decode substrate Dense',
    'core.backbone.final': 'Decode norm',
    'core.backbone.norm': 'Decode substrate norm',
    'core.correction': 'optional bounded second APRA hop (profile "fixed"); independent copy of apra at init',
    'harp.resident': 'bounded resident context: keys, cues, codes (runtime, never serialized)',
}

SHARED = [
    {'tensor': 'core.backbone.embed.weight', 'consumers': ['encode (embedding)', 'Decode readout (tied)',
                                                          'evidence ByteView (rows 0..255)']},
    {'tensor': 'core.backbone.apra / query', 'consumers': ['Core.decision', 'UnifiedTower.latent',
                                                          'ooda_dev.apra.refine_state (prepare_refined)']},
    {'tensor': 'harp.embed / harp.code_proj', 'consumers': ['page evidence encoding',
                                                            'resident byte-code table (derived buffer)']},
]

STATE_SEMANTICS = {
    'learned parameters': 'tower.state_dict (persistent checkpoint)',
    'deterministic operator tables': 'non-persistent buffers: core.backbone.walsh, geometry.key',
    'recurrent state': 'State objects (ERSA cells, conv tails, position, n-gram history); per session',
    'resident context': 'harp.resident non-persistent buffers; bounded 10 MiB; retired explicitly',
    'temporary execution state': 'InferencePlan graphs, action tickets; retired on controlled transitions',
    'temporal records': 'session-owned TEMP policy and publication mailbox',
    'diagnostic accounting': 'session/model counters; never serialized',
}


def parameter_inventory(tower) -> dict:
    modules = []
    for path, module in tower.named_modules():
        params = list(module.named_parameters(recurse=False))
        buffers = list(module._buffers.items())
        if not params and not buffers:
            continue
        top = path.split('.')[0] if path else '<root>'
        component, role, deps = COMPONENTS.get(top, (top, '', []))
        for prefix, text in ROLES.items():
            if path == prefix or path.startswith(prefix + '.'):
                role = text
        live = [(n, b) for n, b in buffers if b is not None]
        modules.append({
            'path': path or '<root>',
            'type': f'{type(module).__module__}.{type(module).__qualname__}',
            'component': component,
            'role': role,
            'parameters': sum(p.numel() for _, p in params),
            'trainable': sum(p.numel() for _, p in params if p.requires_grad),
            'parameter_names': [n for n, _ in params],
            'dtypes': sorted({str(p.dtype) for _, p in params} | {str(b.dtype) for _, b in live}),
            'buffers': [{'name': n, 'elements': None if b is None else b.numel(),
                         'bytes': None if b is None else b.numel() * b.element_size(),
                         'persistent': n not in module._non_persistent_buffers_set} for n, b in buffers],
            'execution_dependencies': deps,
        })

    by_id = defaultdict(list)
    for name, p in tower.named_parameters(remove_duplicate=False):
        by_id[id(p)].append(name)
    storage = defaultdict(list)
    for name, p in tower.named_parameters():
        storage[p.untyped_storage().data_ptr()].append(name)
    components = defaultdict(lambda: {'parameters': 0, 'trainable': 0})
    for name, p in tower.named_parameters():
        entry = components[name.split('.')[0]]
        entry['parameters'] += p.numel()
        entry['trainable'] += p.numel() if p.requires_grad else 0
    persistent_buffer_bytes = sum(b['bytes'] or 0 for m in modules for b in m['buffers'] if b['persistent'])
    other_buffer_bytes = sum(b['bytes'] or 0 for m in modules for b in m['buffers'] if not b['persistent'])
    return {
        'schema': 'elpis-unified-inventory/1',
        'config': tower.config.to_dict(),
        'total_parameters': sum(p.numel() for p in tower.parameters()),
        'trainable_parameters': sum(p.numel() for p in tower.parameters() if p.requires_grad),
        'persistent_buffer_bytes': persistent_buffer_bytes,
        'non_persistent_buffer_bytes': other_buffer_bytes,
        'state_dict_keys': len(tower.state_dict()),
        'components': dict(components),
        'duplicate_parameter_names': [v for v in by_id.values() if len(v) > 1],
        'shared_storage': [v for v in storage.values() if len(v) > 1],
        'declared_shared_relationships': SHARED,
        'state_semantics': STATE_SEMANTICS,
        'component_roles': {k: {'component': v[0], 'role': v[1], 'depends_on': v[2]} for k, v in COMPONENTS.items()},
        'modules': modules,
    }
