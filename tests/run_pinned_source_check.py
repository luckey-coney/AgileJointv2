"""Optional explicit-process source compatibility check; NOT the default suite.

Usage (one fresh process; no installation/network/model/data required):
    python tests/run_pinned_source_check.py

If installed Transformers is not 4.37.2, this process loads the unchanged,
vendored official 4.37.2 modeling_llama.py while retaining the installed support
modules. It then overrides transformers.__version__ ONLY IN THIS PROCESS so the
decoder/test version guards exercise that source. No installed files are edited.
This hybrid check does NOT verify the complete pinned runtime, its package
compatibility, a real LLaVA checkpoint, model quality, GPU kernels or speed.
The normal tests continue to skip numeric tests without installed 4.37.2.
"""
from pathlib import Path
import hashlib
import importlib.metadata
import importlib.util
import os
import sys
import unittest


def main():
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[variable] = "1"
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import transformers
    installed = {name: importlib.metadata.version(name) for name in ("torch", "transformers")}
    print(f"Actual installed packages: {installed}", flush=True)
    if transformers.__version__ != "4.37.2":
        source = root / "third_party/reference/transformers/src/transformers/models/llama/modeling_llama.py"
        data = source.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()
        expected = "bd2269ce1606b6d1aff3b8771022703653318993"
        if blob != expected:
            raise RuntimeError(f"Pinned official modeling_llama.py identity mismatch: {blob}")
        name = "transformers.models.llama.modeling_llama"
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        transformers.LlamaForCausalLM = module.LlamaForCausalLM
        transformers.__version__ = "4.37.2"
        print("HYBRID SOURCE CHECK: official 4.37.2 Llama source + installed support dependencies. "
              "Version marker overridden only in this fresh process; full pinned environment remains unverified.", flush=True)
    else:
        print("Installed pinned Transformers runtime; no source/version overrides applied.", flush=True)
    suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern="test_decoder.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
