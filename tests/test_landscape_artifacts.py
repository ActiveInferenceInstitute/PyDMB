import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


PROGRAMS = ["stuck_state.py", "stuck_state_dynamic_landscape.py"]


@pytest.mark.parametrize("program", PROGRAMS)
def test_seeded_trace_is_reproducible_without_consuming_global_rng(load_source, program):
    module = load_source("Stuck-State-Landscape/" + program)
    before = np.random.get_state()
    first = module.simulate_trace(seed=17, num_iterations=2)
    second = module.simulate_trace(seed=17, num_iterations=2)
    after = np.random.get_state()
    np.testing.assert_array_equal(first.positions, second.positions)
    assert first.trace_id == second.trace_id
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])
    assert first.positions.flags.writeable is False
    with pytest.raises(ValueError, match="seed"):
        module.simulate_trace(seed=None, num_iterations=2)


@pytest.mark.parametrize("program", PROGRAMS)
def test_main_binds_retained_trace_png_and_gif(load_source, tmp_path, program):
    module = load_source("Stuck-State-Landscape/" + program)
    receipt = module.main(output_root=tmp_path, seed=17, num_iterations=2)
    assert receipt["status"] == "succeeded"
    trace = json.loads(Path(receipt["trace"]).read_text(encoding="utf-8"))
    trace_id = trace.pop("trace_id")
    encoded = json.dumps(trace, sort_keys=True, allow_nan=False).encode("utf-8")
    assert hashlib.sha256(encoded).hexdigest() == trace_id == receipt["trace_id"]
    expected = module.simulate_trace(seed=17, num_iterations=2)
    np.testing.assert_array_equal(trace["positions"], expected.positions)
    with Image.open(receipt["plot"]) as plot:
        assert plot.format == "PNG"
        assert plot.info["Description"] == trace_id
    with Image.open(receipt["gif"]) as animation:
        assert animation.format == "GIF"
        assert animation.n_frames == 3
        assert animation.info["comment"] == trace_id.encode("ascii")
        animation.seek(0)
        first_frame = animation.convert("RGB").tobytes()
        animation.seek(2)
        assert animation.convert("RGB").tobytes() != first_frame
    assert list(Path(receipt["gif"]).parent.glob("frame_*.png")) == []


@pytest.mark.parametrize("program", PROGRAMS)
def test_failed_gif_publication_retains_rendered_frames(load_source, tmp_path, program):
    module = load_source("Stuck-State-Landscape/" + program)
    trace = module.simulate_trace(seed=5, num_iterations=1)
    blocked = tmp_path / module.generate_output_filename(trace)
    blocked.mkdir()
    with pytest.raises(OSError):
        module.create_gif(trace, tmp_path)
    assert blocked.is_dir()
    for index in range(2):
        with Image.open(tmp_path / f"frame_{index:03d}.png") as frame:
            assert frame.info["Description"] == trace.trace_id


def test_encoder_failure_preserves_previous_completed_gif(load_source, tmp_path):
    methods = load_source("Stuck-State-Landscape/Stuck_State_Config_Methods.py")
    destination = tmp_path / "completed.gif"
    first = Image.new("RGB", (8, 8), "red")
    second = Image.new("RGB", (8, 8), "blue")
    try:
        methods.save_gif([first, second], destination, trace_id="previous")
        previous = destination.read_bytes()
        with pytest.raises((AttributeError, TypeError)):
            methods.save_gif([first, object()], destination, trace_id="failed")
        assert destination.read_bytes() == previous
        assert list(tmp_path.glob("*.gif")) == [destination]
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("program", PROGRAMS)
def test_completed_run_is_not_overwritten_by_another_run(load_source, tmp_path, program):
    module = load_source("Stuck-State-Landscape/" + program)
    first = module.main(output_root=tmp_path, seed=9, num_iterations=1)
    previous = {name: Path(first[name]).read_bytes() for name in ("trace", "plot", "gif")}
    second = module.main(output_root=tmp_path, seed=9, num_iterations=1)
    assert first["trace_id"] == second["trace_id"]
    assert Path(first["trace"]).parent != Path(second["trace"]).parent
    assert all(Path(first[name]).read_bytes() == content for name, content in previous.items())
