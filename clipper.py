"""
Root wrapper for standalone usage: imports from context_clipper package.
"""

from context_clipper.clipper import *
from context_clipper.clipper import __all__

if __name__ == "__main__":
    import context_clipper.clipper as _core
    # Run built-in test block when executed directly
    import sys
    sys.modules["__main__"] = _core
    exec(open(_core.__file__).read())
