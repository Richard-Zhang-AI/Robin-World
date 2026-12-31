"""Resolve portable paths stored in Stage-C evaluation metadata."""
import json
from pathlib import Path


class DataPaths:
    """Resolve relative paths and optionally relocate original absolute paths.

    An optional ``path_map.json`` in the root maps original absolute prefixes to
    directories relative to that root. Mapping preserves the original manifest
    bytes and therefore the byte offsets stored in the clip indexes.
    """

    def __init__(self, root):
        self.root = Path(root)
        mapping = self.root / "path_map.json"
        self.mapping = json.loads(mapping.read_text()) if mapping.is_file() else {}
        if not isinstance(self.mapping, dict):
            raise ValueError(f"Expected a JSON object in {mapping}")

    def __call__(self, value, *, base=None):
        text = str(value)
        path = Path(text)
        for original in sorted(self.mapping, key=len, reverse=True):
            prefix = original.rstrip("/")
            if text == prefix or text.startswith(prefix + "/"):
                target = Path(self.mapping[original])
                if not target.is_absolute():
                    target = self.root / target
                suffix = text[len(prefix):].lstrip("/")
                return target / suffix if suffix else target
        if path.is_absolute():
            return path
        return (Path(base) if base is not None else self.root) / path
