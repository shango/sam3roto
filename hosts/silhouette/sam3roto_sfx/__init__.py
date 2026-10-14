"""SAM 3 Roto importer for Silhouette (PRD 10.5, FR-EXP-05): reads the `.rbj` the app
exports and builds a Roto node with a layer per object. Install notes: `README.md`.

Inside Silhouette, importing this package registers the action. Outside it (CPU tests) only
the pure `convert` module is used.
"""

try:
    import fx  # noqa: F401  # pyright: ignore[reportMissingImports]
except ImportError:
    pass
else:
    from . import action

    action.register()
