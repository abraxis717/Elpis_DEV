"""Disjoint analytic preflight. Does not touch any R20L prospective seed bank."""
from __future__ import annotations
import json
from time import perf_counter
from .voi_reference import PublicSource, PublicScene, ExactVOI


def main():
    cases={
      'strong_complementary': PublicScene((PublicSource('A',.95,.045),PublicSource('B',.95,.045))),
      'weak_complementary': PublicScene((PublicSource('A',.6,.045),PublicSource('B',.6,.045))),
      'all_A': PublicScene(tuple(PublicSource('A',.95,.045) for _ in range(12))),
      'AAAB': PublicScene((PublicSource('A',.8,.045),PublicSource('A',.8,.045),PublicSource('A',.8,.045),PublicSource('B',.97,.045))),
      'expensive_complementary': PublicScene((PublicSource('A',.95,.16),PublicSource('B',.95,.16))),
    }
    for name,scene in cases.items():
        t=perf_counter()
        result=ExactVOI(scene).solve()
        print('REFERENCE='+json.dumps({'case':name,'value':round(result.value,9),'action':result.choice,'n_states':result.visited_states,'elapsed_ms':round(1000*(perf_counter()-t),2)},sort_keys=True))
if __name__=='__main__':main()
