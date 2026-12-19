"""Install the capture hook inside a private ephemeral worker image before engine start."""

import argparse
import hashlib
from pathlib import Path

PINNED_SOURCE = "1ce3fe74a0f136f58a260c067f71f1dcd4c85f5608e01173377f3a82fe47dea6"
MARKER = '        return sites.squeeze(probs, spec, {"query": 0, "heads": 1, "key": 2}), provenance'
HOOK = """        from experiments.manyih.phase5.capture import observe
        observe(self, probs, "/tmp/manyih-phase5-control.json")
"""


def patched(source):
    if hashlib.sha256(source).hexdigest() != PINNED_SOURCE:
        raise ValueError("Unexpected NNceptor kernel source")
    text = source.decode()
    if text.count(MARKER) != 1:
        raise ValueError("Ambiguous attention probe instrumentation site")
    return text.replace(MARKER, HOOK + MARKER).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel_file", type=Path)
    path = parser.parse_args().kernel_file
    result = patched(path.read_bytes())
    path.write_bytes(result)
