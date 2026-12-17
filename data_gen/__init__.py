"""Random fields and batched reference solvers for training-data generation."""

from data_gen.random_fields import generate_field_2d, generate_constrained_data
from data_gen.batch_solver import BatchedReferenceUzawa

__all__ = [
    "generate_field_2d",
    "generate_constrained_data",
    "BatchedReferenceUzawa",
]
