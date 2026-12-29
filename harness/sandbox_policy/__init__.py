"""OS-native sandbox policy assembly (Seatbelt + bwrap).

Layer 2 of the 3-layer sandbox. AST allowlist + post-exec snapshot continue
to live in :mod:`harness.sandbox`; the kernel does the filesystem and
network confinement here.
"""
