"""Single source of truth for the VRTY runtime version.

Kept in a leaf module with no other imports so ``vrty/__init__.py`` can
re-export it and other modules (``composite.py``, ``data_loader.py``) can
import it without circular-import risk.
"""

__version__ = "1.0.1"
