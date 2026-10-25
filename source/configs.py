"""
SAE shapes that the kernels are tested and benchmarked on.

Every shape is named after its sizes. The name d640-n16k-k32 has d_in = 640, d_sae = 16 x 1024 and
k = 32.

Table 2 of the proposal defines four target configurations, which it calls C1 to C4, one for each
base model width. The development shapes are the ones the first kernels were tuned on. They use
Gemma 3 270M, which has d_in = 640, with a dictionary of 16k or 64k latents.
"""

from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_BATCH = 4096


@dataclass(frozen=True)
class SAEShape:
    """
    The sizes of one SAE training step.

    A step trains on `batch` tokens. Each token is a vector of width `d_in`. The SAE has `d_sae`
    latents, and `k` of them are active for each token.
    """

    name: str
    d_in: int
    d_sae: int
    k: int
    batch: int = DEFAULT_BATCH
    base_model: str | None = None

    @property
    def expansion_factor(self) -> float:
        return self.d_sae / self.d_in

    @property
    def active_fraction(self) -> float:
        """The fraction of latents that are active for each token. The proposal calls it sigma."""
        return self.k / self.d_sae

    @property
    def ideal_speedup(self) -> float:
        """
        The speedup predicted by Equation (4) of the proposal.

        The dense step costs six encoder-sized matrix products. The sparse step costs one, plus five
        products that only touch the active fraction of the latents.
        """
        return 6.0 / (1.0 + 5.0 * self.active_fraction)

    def latent_tensor_bytes(self, element_size: int = 4) -> int:
        """The size of the batch by d_sae latent tensor that the dense step writes and reads."""
        return self.batch * self.d_sae * element_size


PROPOSAL_CONFIGS: tuple[SAEShape, ...] = (
    SAEShape("d640-n20k-k32", d_in=640, d_sae=20_480, k=32, base_model="Gemma 3 270M"),
    SAEShape("d1024-n32k-k32", d_in=1024, d_sae=32_768, k=32, base_model="Qwen3 0.6B"),
    SAEShape("d1152-n36k-k32", d_in=1152, d_sae=36_864, k=32, base_model="Gemma 3 1B"),
    SAEShape("d2048-n32k-k64", d_in=2048, d_sae=32_768, k=64, base_model="Qwen3 1.7B"),
)

DEVELOPMENT_SHAPES: tuple[SAEShape, ...] = (
    SAEShape("d640-n16k-k32", d_in=640, d_sae=16_384, k=32),
    SAEShape("d640-n16k-k64", d_in=640, d_sae=16_384, k=64),
    SAEShape("d640-n16k-k128", d_in=640, d_sae=16_384, k=128),
    SAEShape("d640-n64k-k64", d_in=640, d_sae=65_536, k=64),
)

# The AuxK loss decodes d_in / 2 = 320 dead latents per token, so the decoder also runs with k = 320.
AUXK_SHAPES: tuple[SAEShape, ...] = (SAEShape("d640-n16k-k320", d_in=640, d_sae=16_384, k=320),)

SHAPE_SETS: dict[str, tuple[SAEShape, ...]] = {
    "proposal": PROPOSAL_CONFIGS,
    "dev": DEVELOPMENT_SHAPES,
    "auxk": AUXK_SHAPES,
}


def resolve_shapes(names: Iterable[str]) -> list[SAEShape]:
    """
    Turns a list of names into shapes, keeping their order.

    A name can be a shape set, such as "dev", or a single shape, such as "d1024-n32k-k32".
    """
    shapes = {shape.name: shape for group in SHAPE_SETS.values() for shape in group}
    resolved: list[SAEShape] = []
    for name in names:
        if name in SHAPE_SETS:
            resolved.extend(SHAPE_SETS[name])
        elif name in shapes:
            resolved.append(shapes[name])
        else:
            known = ", ".join(sorted(SHAPE_SETS) + sorted(shapes))
            raise ValueError(f"unknown shape or shape set {name!r}. Known names are {known}.")
    return resolved
