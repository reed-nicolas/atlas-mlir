import pytest

from atlas_mlir.exactness.check_model import checked_launch_trace


def test_launch_trace_binds_each_retirement_to_its_image():
    images = [dict(sha256=digest, launch_instruction_bound=bound) for digest, bound in (("A", 7), ("B", 11))]
    deployment = dict(provider=dict(images=images), calls=[dict(launches_per_invocation=2)],
                      launch_image_indices=[[1, 0]])
    launches = [dict(image_sha256="B", instructions=10), dict(image_sha256="A", instructions=7)]
    assert checked_launch_trace(deployment, launches) == [[1, 10], [0, 7]]
    for replacement in (dict(instructions=8), dict(image_sha256="B"), dict(instructions=0)):
        with pytest.raises(AssertionError, match="proof"):
            checked_launch_trace(deployment, [launches[0], launches[1] | replacement])
    with pytest.raises(ValueError):
        checked_launch_trace(deployment, launches[:1])
    with pytest.raises(AssertionError, match="index"):
        checked_launch_trace(dict(deployment, launch_image_indices=[[1, -1]]), launches)
