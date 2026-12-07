"""Offline deterministic hybrid contract benchmark; not a RaBitQ comparison."""

import json

import numpy as np

from dyadelta import HybridMemory, HybridMemoryConfig


def evaluate(adaptive: bool, seed: int = 20261207) -> dict:
    rng = np.random.default_rng(seed)
    dimension, capacity = 32, 32
    memory = HybridMemory(HybridMemoryConfig(dimension, 4, capacity, 2800, 4, adaptive))
    truth = {}
    queries = certified = correct = false_certified = transfers = 0
    pole = rng.normal(size=dimension)
    pole /= np.linalg.norm(pole)
    for i in range(96):
        key = (pole + 0.02 * rng.normal(size=dimension)
               if i < 32 else rng.normal(size=dimension))
        key /= np.linalg.norm(key)
        value = np.array([i, 1, -2, 3], dtype=np.float32)
        result = memory.write(i, key, value)
        if result.evicted_id is not None:
            del truth[result.evicted_id]
        truth[i] = key
        transfers += int(result.donor is not None)
        for q in (key, rng.normal(size=dimension)):
            gold = max(truth, key=lambda record, q=q: float(truth[record] @ q))
            answer = memory.read(q, fallback="approximate")
            queries += 1
            correct += int(answer.record_id == gold)
            certified += int(answer.certified)
            false_certified += int(answer.certified and answer.record_id != gold)
    assert false_certified == 0
    assert memory.state_bytes <= memory.config.budget
    return {
        "adaptive": adaptive, "queries": queries, "correct": correct,
        "certified": certified, "false_certified": false_certified,
        "transfers": transfers, "state_bytes": memory.state_bytes,
        "budget": memory.config.budget,
    }


if __name__ == "__main__":
    print(json.dumps([evaluate(False), evaluate(True)], indent=2))
