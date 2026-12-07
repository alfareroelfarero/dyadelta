from dyadelta import DyadeltaConfig, DyadeltaMemory, HybridMemory, HybridMemoryConfig


def test_public_aliases_and_demo_contract():
    assert DyadeltaMemory is HybridMemory
    assert DyadeltaConfig is HybridMemoryConfig
    memory = DyadeltaMemory(DyadeltaConfig(8, 2, 4, 1024))
    memory.write(1, [1, 0, 0, 0, 0, 0, 0, 0], [3, 4])
    result = memory.read([1, 0, 0, 0, 0, 0, 0, 0])
    assert result is not None and result.certified
    assert memory.read_id(1).tolist() == [3, 4]
