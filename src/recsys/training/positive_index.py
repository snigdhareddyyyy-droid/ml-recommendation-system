
"""Compact lookup of known positive training interactions."""

import numpy as np
import torch


class TrainingPositiveIndex:

    def __init__(
        self,
        users,
        items,
        num_users,
        num_items,
    ):

        if num_users <= 0 or num_items <= 0:
            raise ValueError("Invalid entity counts")

        if users.shape != items.shape:
            raise ValueError("Interaction shapes must match")

        users = users.cpu().numpy()
        items = items.cpu().numpy()

        # Eight movie indicators per byte
        self.bits = np.zeros(
            (num_users, (num_items + 7) // 8),
            dtype=np.uint8,
        )

        # Build in chunks to limit temporary memory
        chunk_size = 1_000_000

        for start in range(0, len(users), chunk_size):

            u = users[start:start + chunk_size]
            i = items[start:start + chunk_size]

            byte_indices = i // 8

            bit_values = np.left_shift(
                np.uint8(1),
                (i % 8).astype(np.uint8),
            )

            np.bitwise_or.at(
                self.bits,
                (u, byte_indices),
                bit_values,
            )

    def batch_mask(self, users, items):

        users = users.cpu().numpy()
        items = items.cpu().numpy()

        byte_indices = items // 8

        bit_values = np.left_shift(
            np.uint8(1),
            (items % 8).astype(np.uint8),
        )

        values = self.bits[
            users[:, None],
            byte_indices[None, :],
        ]

        mask = (
            values & bit_values[None, :]
        ) != 0

        return torch.from_numpy(mask)
