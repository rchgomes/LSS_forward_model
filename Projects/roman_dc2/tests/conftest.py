"""Tests of the Roman DC2 project: `pytest Projects/roman_dc2/tests` from the repository root.

They run on synthetic simulations and fake configurations; none needs or contains the truth of the challenge.
"""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
for p in (PROJECT, PROJECT / 'tools', PROJECT.parents[1]):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
