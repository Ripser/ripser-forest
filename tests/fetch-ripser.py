"""Download upstream Ripser, the reference of the tests and benchmarks, at a fixed commit.

Writes ripser.cpp (github.com/Ripser/ripser, commit 01add51) and the hash map that it can use,
robin-hood-hashing/src/include/robin_hood.h (github.com/martinus/robin-hood-hashing, commit
7b00237, the version that Ripser refers to), and accepts them only if their SHA-256 is the one
recorded here.

Usage: python3 -I tests/fetch-ripser.py OUTPUT_DIR
"""
import hashlib, sys, urllib.request
from pathlib import Path

FILES = {
    'ripser.cpp': (
        'https://raw.githubusercontent.com/Ripser/ripser/'
        '01add51ff64aaf40889483260cc5c3b7d0f2a1e7/ripser.cpp',
        '6ef9c828944316974ed62408a55b351cba896c8e548eb7193af733d005585bf0'),
    'robin-hood-hashing/src/include/robin_hood.h': (
        'https://raw.githubusercontent.com/martinus/robin-hood-hashing/'
        '7b00237399cec62ee5795f9013cf5df8de596e69/src/include/robin_hood.h',
        '282431d4ffe575fb5de2ee434ef00420a0eb97fd8a79fd4bb54088a2adc27d22'),
}
for name, (url, expected) in FILES.items():
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        sys.exit(f'{name}: SHA-256 {digest} differs from the recorded {expected}')
    target = Path(sys.argv[1]) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
