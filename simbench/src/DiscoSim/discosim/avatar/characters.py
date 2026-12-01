"""Moved to discosim.core.characters: the registry is a name -> (path, height) table with no avatar code, and
core.config resolves character names with it. This alias keeps `discosim.avatar.characters` working (same module object)."""
import sys
from discosim.core import characters as _impl

if __name__ == "__main__":
    _impl._main()
else:
    sys.modules[__name__] = _impl
