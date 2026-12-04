"""Minimal import shim. V5 inference does not inspect the workbook."""
def load_workbook(*args, **kwargs):
    raise RuntimeError('openpyxl is only needed by the unused training-data discovery path')
