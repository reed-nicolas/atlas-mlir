from atlas_mlir.export_intake import host_math_contract


def test_host_math_contract_declares_the_built_rv64_archive(tmp_path):
    from merlin.compiler.lower.c.unary_math import validate_policy
    from atlas_mlir.deploy import digest

    contract = host_math_contract(tmp_path)
    assert validate_policy(contract) == contract
    assert contract["linkage"]["archive_sha256"] == digest(tmp_path / "rv64" / "libmerlin-host-math.a")
