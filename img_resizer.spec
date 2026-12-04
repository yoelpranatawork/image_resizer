# -*- mode: python ; coding: utf-8 -*-
import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

datas = []
binaries = []
hiddenimports = []
tmp_ret = collect_all('spandrel')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('torchvision')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['app.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

# Sync root VC++ runtime DLLs with Windows System32 so torch/c10.dll does not
# mix Python's older vcruntime140/msvcp140 with newer System32 CRT DLLs.
_CRT_DLLS = {
    'msvcp140.dll',
    'msvcp140_atomic_wait.dll',
    'vcruntime140.dll',
    'vcruntime140_1.dll',
}
_filtered_binaries = [
    entry
    for entry in a.binaries
    if not (
        Path(entry[0]).parent == Path('.')
        and Path(entry[0]).name.lower() in _CRT_DLLS
    )
]
_system32 = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32'
for _dll in sorted(_CRT_DLLS):
    _src = _system32 / _dll
    if _src.is_file():
        _filtered_binaries.append((_dll, str(_src), 'BINARY'))

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='img_resizer',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    _filtered_binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=sorted(_CRT_DLLS),
    name='img_resizer',
)
