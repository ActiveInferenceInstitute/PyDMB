"""Source-loading fixtures; no driver or simulation is executed during collection."""
import importlib.util
from pathlib import Path
import sys
import uuid

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def load_source():
    names = []
    previous_path = sys.path[:]
    landscape_module_present = "Stuck_State_Config_Methods" in sys.modules
    sys.path.insert(0, str(ROOT / "Stuck-State-Landscape"))

    def load(relative_path):
        name = "pydmb_test_" + uuid.uuid4().hex
        spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
        module = importlib.util.module_from_spec(spec)
        names.append(name)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    yield load
    for name in names:
        sys.modules.pop(name, None)
    if not landscape_module_present:
        sys.modules.pop("Stuck_State_Config_Methods", None)
    sys.path[:] = previous_path
