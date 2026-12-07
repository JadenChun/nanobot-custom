"""General-purpose computer use on top of cua-driver (see docs/computer-use/DESIGN.md).

Only ``cua_adapter`` touches ``cua_driver``, and only lazily, so this package
imports without the ``computer-use`` extra.
"""
