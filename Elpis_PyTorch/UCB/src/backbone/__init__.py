"""Unified cognitive backbone package (P2).

Regular package (explicit __init__) so it is resolved deterministically regardless
of other trees on sys.path (e.g. the TBCC R10B reference tree carries its own
`backbone.py` module that would otherwise outrank a namespace portion).
"""