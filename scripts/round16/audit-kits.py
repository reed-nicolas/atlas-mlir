"""Audit the round-16 executed pairs using the established round-13 checker."""
from pathlib import Path

source = Path('scripts/round13/audit-kits.py')
code = source.read_text().replace('receipts/round13', 'receipts/round16')
exec(compile(code, str(source), 'exec'), {'__name__': '__main__'})
