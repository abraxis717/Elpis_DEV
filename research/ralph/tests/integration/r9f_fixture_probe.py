"""Does the torch-free ``ArchiveSession`` return the same evidence pages as the Tower's ``select``?

Run as a script with PYTHONPATH naming research/ralph/src, research/pytorch/src and this
directory (the probe never changes sys.path). For every entity and alias name of the seeded R9F
suite it issues ``<NAME> val`` through ``TowerRetriever`` against a real Session and against the
fixture and compares the returned (address, page) tuples and the refused-record counts. Prints
one JSON object.
"""
import argparse
import json

import torch
from elpis_tower.architectures.hybrid import Tower
from elpis_tower.config import Geometry
from elpis_tower.runtime.session import Session

from archive_fixture import ArchiveSession, identity
from ralph.integration.active_bench import make_suite
from ralph.integration.tower_active import TowerRetriever

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=9)
ap.add_argument("--tasks", type=int, default=150)
args = ap.parse_args()

suite = make_suite(args.seed, args.tasks)
geometry = Geometry(dim=16, layers=1, heads=2, key=4, value=4, conv=2, local_width=32, expert_width=16, chunk=8)
model = Tower(geometry, mode="DENSE_ACTIVE", target=300000, seed=3).eval()
archive = torch.tensor([list(b"".join(suite.pages))], dtype=torch.long)
active = b"Key " + suite.truths[0].task.entity.encode() + b" val: "


def encode(query: bytes) -> torch.Tensor:
    return torch.tensor([list(query)], dtype=torch.long)


names = sorted({n for t in suite.truths for n in (t.task.entity,) + t.aliases})
with torch.no_grad():
    real = Session(model, archive, encode(active), capacity=1048576, hops=3, instruction_positions=0)
    fake = ArchiveSession(suite.pages, active=active)
    identical, differing = 0, []
    for name in names:
        query = name.encode() + b" val"
        r, f = TowerRetriever(real, encode, budget=1), TowerRetriever(fake, identity, budget=1)
        got_r, got_f = r.select(query), f.select(query)
        if got_r == got_f and r.refused == f.refused:
            identical += 1
        else:
            differing.append(name)
print(json.dumps({"queries": len(names), "identical": identical, "differing": differing[:10],
                  "archive_pages": len(suite.pages)}))
