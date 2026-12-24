"""Model-free contracts for AnySolv batched neighbor construction."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms

from maple.function.calculator.extra_correction.anysolv import AnySolvCorrection


@pytest.fixture(params=("cpu", "cuda:0"))
def device(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return request.param


def _correction(device: str = "cpu") -> AnySolvCorrection:
    correction = AnySolvCorrection.__new__(AnySolvCorrection)
    correction.device = device
    correction._atomic_data_cls = SimpleNamespace
    correction._solvent_vector = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    return correction


def _atoms(positions, *, charge=0, mult=1) -> Atoms:
    atoms = Atoms("H" * len(positions), positions=np.asarray(positions, dtype=float))
    atoms.info.update(charge=charge, mult=mult)
    return atoms


def _oracle(members, cutoff=6.0, max_neighbors=300):
    edges = []
    counts = []
    offset = 0
    for atoms in members:
        positions = np.asarray(atoms.positions, dtype=np.float32)
        distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
        count = 0
        for destination in range(len(atoms)):
            neighbors = np.flatnonzero(
                (distances[destination] <= cutoff)
                & (np.arange(len(atoms)) != destination)
            )
            if neighbors.size > max_neighbors:
                order = np.argsort(distances[destination, neighbors])
                neighbors = neighbors[order]
                threshold = distances[destination, neighbors][max_neighbors] + 0.01
                neighbors = neighbors[distances[destination, neighbors] <= threshold]
            edges.extend((int(source + offset), destination + offset) for source in neighbors)
            count += len(neighbors)
        counts.append(count)
        offset += len(atoms)
    return np.asarray(edges, dtype=np.int64).T.reshape(2, -1), counts


@pytest.mark.parametrize(
    "members",
    [
        [_atoms([[0, 0, 0], [1, 0, 0]]), _atoms([[0, 0, 0], [0, 2, 0]])],
        [_atoms([[0, 0, 0]]), _atoms([[0, 0, 0], [7, 0, 0], [0, 1, 0]])],
    ],
    ids=("equal-size", "mixed-size-with-singleton"),
)
def test_batch_fields_and_member_offsets_match_independent_oracle(members, device):
    data = _correction(device)._build_batch_data(members)
    expected_edges, expected_counts = _oracle(members)

    np.testing.assert_array_equal(data.edge_index.cpu(), expected_edges)
    assert data.nedges.tolist() == expected_counts
    assert data.natoms.tolist() == [len(member) for member in members]
    assert data.batch.tolist() == [i for i, member in enumerate(members) for _ in member]
    assert data.atomic_numbers.tolist() == [int(z) for member in members for z in member.numbers]
    assert data.charge.tolist() == [0] * len(members)
    assert data.spin.tolist() == [1] * len(members)
    assert data.dataset == ["omol"] * len(members)
    assert data.cell.shape == (len(members), 3, 3)
    assert data.cell_offsets.shape == (sum(expected_counts), 3)
    assert data.solvent.shape == (len(members), 8)


def test_cutoff_includes_exact_boundary_and_excludes_next_float32_value(device):
    outside = float(np.nextafter(np.float32(6.0), np.float32(np.inf)))
    members = [_atoms([[0, 0, 0], [6.0, 0, 0], [0, outside, 0]])]
    data = _correction(device)._build_batch_data(members)
    expected_edges, expected_counts = _oracle(members)

    np.testing.assert_array_equal(data.edge_index.cpu(), expected_edges)
    assert data.nedges.tolist() == expected_counts
    assert {(int(source), int(destination)) for source, destination in data.edge_index.T} == {
        (0, 1), (1, 0)
    }


def test_neighbor_cap_keeps_max_neighbors_plus_one_and_distance_ties(device):
    # For atom zero and max_neighbors=2: distances 1, 2, 3, 3.005, 4 retain
    # the first three plus the documented +0.01 A degeneracy tie.
    members = [_atoms([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [3.005, 0, 0], [4, 0, 0]])]
    data = _correction(device)._build_batch_data(members, max_neighbors=2)
    expected_edges, expected_counts = _oracle(members, max_neighbors=2)

    np.testing.assert_array_equal(data.edge_index.cpu(), expected_edges)
    assert data.nedges.tolist() == expected_counts
    sources_to_zero = data.edge_index[0, data.edge_index[1] == 0].tolist()
    assert sources_to_zero == [1, 2, 3, 4]


def test_all_zero_edge_members_produce_empty_consistent_tensors(device):
    members = [_atoms([[0, 0, 0]]), _atoms([[0, 0, 0], [7, 0, 0]])]
    data = _correction(device)._build_batch_data(members)

    assert data.edge_index.shape == (2, 0)
    assert data.nedges.tolist() == [0, 0]
    assert data.cell_offsets.shape == (0, 3)


def test_large_member_uses_pinned_cell_list_and_preserves_batch_offsets(monkeypatch, device):
    calls = []

    def cell_list(positions, cutoff):
        calls.append((positions.shape, cutoff, positions.device.type))
        return torch.tensor([[0, 2000], [2000, 0]], device=positions.device)

    monkeypatch.setitem(sys.modules, "anysolv.data", SimpleNamespace(radius_graph_cell_list=cell_list))
    large = _atoms(np.column_stack((np.arange(2001) * 7.0, np.zeros((2001, 2)))))
    members = [_atoms([[0, 0, 0]]), large]
    data = _correction(device)._build_batch_data(members)

    assert calls == [((2001, 3), 6.0, device.split(":")[0])]
    assert data.nedges.tolist() == [0, 2]
    np.testing.assert_array_equal(data.edge_index.cpu(), [[1, 2001], [2001, 1]])
