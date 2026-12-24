"""Drive ParmFit optimizers with joint evaluations of their pending geometries."""

from __future__ import annotations

import numpy as np

from maple.function.calculator._batch import energy_forces_images

from .optimizer import project_forces


class _BatchScanOptimizer:
    def __init__(self, optimizers, batch_size=None):
        self.optimizers = list(optimizers)
        self.batch_size = batch_size
        self.active: list[int] = []
        count = len(self.optimizers)
        self.energies = np.zeros(count)
        self.forces = [None] * count
        self.iterations = np.zeros(count, dtype=int)
        self.converged = np.zeros(count, dtype=bool)
        self._steps = [None] * count
        self._requests = [None] * count
        for index, optimizer in enumerate(self.optimizers):
            self.replace(index, optimizer)

    def replace(self, index, optimizer):
        self.optimizers[index] = optimizer
        self.iterations[index] = 0
        self.converged[index] = False
        self._steps[index] = optimizer._iterate(batch=True)
        self._requests[index] = next(self._steps[index])
        self.active.append(index)
        self.active.sort()

    def step(self):
        indices = self.active.copy()
        if not indices:
            return []
        requests = [self._requests[index] for index in indices]
        energies, forces = energy_forces_images(
            [atoms for atoms, _, _ in requests], batch_size=self.batch_size,
        )
        finished = []
        for index, request, energy, force in zip(indices, requests, energies, forces):
            atoms, constraints, use_projection = request
            if use_projection and constraints.has_any:
                force = project_forces(atoms.get_positions(), force, constraints)
            self.energies[index] = energy
            self.forces[index] = force
            try:
                self._requests[index] = self._steps[index].send((energy, force))
            except StopIteration as done:
                _, energy, force, iteration, converged = done.value
                self.energies[index] = energy
                self.forces[index] = force
                self.iterations[index] = iteration
                self.converged[index] = converged
                self.active.remove(index)
                finished.append(index)
        return finished

    def close(self):
        for steps in self._steps:
            if steps is not None:
                steps.close()

    def run(self):
        try:
            while self.active:
                self.step()
            return [optimizer.atoms for optimizer in self.optimizers]
        finally:
            self.close()


class BatchLBFGS(_BatchScanOptimizer):
    pass


class BatchCGBS(_BatchScanOptimizer):
    pass


class BatchCGWS(_BatchScanOptimizer):
    pass
