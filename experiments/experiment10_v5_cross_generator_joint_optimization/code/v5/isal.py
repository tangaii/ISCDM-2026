"""Compatibility shim for the absent optional python-isal accelerator.

The upstream code only uses igzip.open for gzip-compatible byte streaming.
Python's gzip reader preserves the decoded NIfTI byte stream exactly.
"""
import gzip
igzip = gzip
