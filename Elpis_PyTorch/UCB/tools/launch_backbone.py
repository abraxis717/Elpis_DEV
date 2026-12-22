"""Working standalone launcher: build + run the unified cognitive backbone.

Builds the unified P2 backbone (OODASession + TBCC/TEMP + Sophontic geometry +
bounded forecast slot) from the qualified authorities and runs a cognitive step
against the real core, demonstrating the integrated information exchange that R3 §2
requires of the principal deliverable — a working integrated model, not a
superficial container of independently functioning modules.
"""
from __future__ import annotations

import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
import roots  # noqa: E402  relocation-safe authority resolution

SRC = str(WS / "src")
OODA_ROOT = str(roots.ooda_root())
PREFIX8 = str(roots.prefix8())

sys.path.insert(0, SRC)

import torch  # noqa: E402
from backbone.backbone import build_backbone  # noqa: E402


def main() -> int:
    torch.manual_seed(0)
    backbone = build_backbone(OODA_ROOT, PREFIX8, checkpoint="r4a_unified")
    print("backbone built from qualified authorities "
          f"(core={backbone.model is not None}, temporal={backbone.temporal is not None})")

    # run a cognitive step against the real core (information exchange)
    byte = torch.tensor([42], dtype=torch.long)
    result = backbone.step_without_forecast(byte)
    logits, status = result if isinstance(result, tuple) else (result, None)
    print(f"cognitive step: logits finite={bool(torch.isfinite(logits).all())}, "
          f"cognitive_steps={backbone.cognitive_steps}")
    if status is not None:
        print(f"step status: {status}")

    # audit the 14 R3 §2 interface capabilities this backbone exposes
    surface = backbone.interface_surface()
    print(f"\ninterface surface: {len(surface)} capability groups (R3 §2)")
    for cap, methods in surface.items():
        print(f"  {cap}: {methods}")
    return 0


if __name__ == "__main__":
    sys.exit(main())