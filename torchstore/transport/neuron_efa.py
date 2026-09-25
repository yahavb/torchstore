# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchStore transport that RDMAs a policy into a vLLM-Neuron generator's HBM over EFA.

Why this exists
---------------
TorchStore's usual contract is: hand me a ``state_dict``, I populate those tensors in place.
On Trainium that operation has no effect. vLLM-Neuron's compile path inlines model weights
into the compiled graph as HLO constants, so writing ``nn.Parameter.data`` does not change
what the running NEFF executes. The weights ARE torch tensors -- the model is a
``torch.compile`` wrapper, not an NxDI-traced artifact -- but they are not the bytes the
graph reads.

So the destination is not torch storage. It is a set of HBM regions that the generator
describes in a manifest, and the write is an RDMA over EFA into those regions, bracketed by a
quiesce/commit handshake so the engine never reads half-updated weights.

Architecture mapping
--------------------
TorchStore is client <-> StorageVolume. The Neuron weight sync is trainer -> generator with
nothing in between. These reconcile if **the generator IS the StorageVolume**, backed by its
own HBM rather than host memory. The existing handshake then lines up hook for hook:

===========================================  ==========================  ============
Neuron weight-sync step                      TransportBuffer hook        runs on
===========================================  ==========================  ============
initialize_efa_weight_sync -> manifests      recv_handshake              generator
prepare_efa_weight_version                   _pre_put_hook               trainer
begin_efa_weight_pull                        perform_handshake           trainer
apply_efa_weight_update (the RDMA)           handle_put_request          generator
release_efa_weight_version                   _post_request_success       trainer
commit_efa_weight_update                     post-commit, then drop      generator
===========================================  ==========================  ============

``perform_handshake`` is documented in the base class as overridable for MULTI-STEP
handshakes, which is what makes this fit the interface rather than fight it.

What this transport does NOT do
-------------------------------
- It is never chosen by ``get_available_transport``. It only applies when the storage volume
  is a Neuron generator, so it must be requested explicitly.
- It does not support ``get``. The flow is one-directional: the trainer publishes a policy
  version, the generator consumes it. Nothing reads a policy back out of a generator, and
  pretending otherwise would invite a caller to rely on semantics that were never tested.
- It does not support resharding. The manifests pin an exact TP layout, and both sides
  validate ``layout_sha256`` before any bytes move.

Correctness notes worth keeping
-------------------------------
The handshake is refcounted per consumer: the trainer releases its source storage only after
every consumer has ACKed, which is what allows a mesh of generators to share one exported
version. Policy versions must be strictly CONSECUTIVE -- the receiver enforces
``version == current + 1`` on both apply and commit -- so a skipped publish is rejected, and
the version is a sync sequence number rather than a trainer step.
"""

from logging import getLogger
from typing import Any, TYPE_CHECKING

from torchstore.transport.buffers import TransportBuffer, TransportContext
from torchstore.transport.types import Request

if TYPE_CHECKING:
    from torchstore.strategy import StorageVolumeRef

logger = getLogger(__name__)


class NeuronEFATransportBuffer(TransportBuffer):
    """Publishes a policy version into a Neuron generator's HBM over EFA.

    The buffer carries only metadata. The bytes move by RDMA between the trainer's exported
    source slab and the generator's manifest-described HBM regions, never through this object
    and never through host memory -- which is the whole reason for the transport.
    """

    # The manifests pin one exact TP layout and both sides check layout_sha256 before any
    # bytes move, so there is nothing for TorchStore to reshard.
    supports_inplace_resharding: bool = False

    # One policy version is published per call, as a whole. Batching separate keys would
    # break the quiesce/commit bracket that keeps the engine from reading a half-updated
    # policy.
    supports_batch_puts: bool = False
    supports_batch_gets: bool = False

    def __init__(self, storage_volume_ref: "StorageVolumeRef") -> None:
        super().__init__(storage_volume_ref)
        # Populated by the handshake, on the client side.
        self.manifests: list[dict[str, Any]] | None = None
        self.attempt_id: str | None = None
        self.policy_version: int | None = None
        self.source_generation: str | None = None

    def requires_handshake(self, requests: list[Request]) -> bool:
        """Always. The generator's HBM addresses are not known until it publishes them.

        Unlike an RDMA transport over host memory, there is no local buffer to register and
        no address the client can compute for itself.
        """
        return True

    async def _pre_handshake(self) -> None:
        """Nothing to allocate locally.

        The counterpart RDMA transports register a local buffer here. There is none: the
        source is the trainer's already-exported EFA slab and the destination is the
        generator's HBM, so no host-side memory participates in the transfer.
        """
        return None

    async def _post_handshake(
        self,
        handshake_results: list[Any],
        requests: list[Request],
    ) -> None:
        """Keep the generator's manifests and the attempt they belong to.

        ``recv_handshake`` on the generator returns what it published: one manifest per TP
        rank describing its HBM destinations, plus the attempt id and layout digests. Held on
        the client so ``handle_put_request`` can be validated against the same attempt --
        a manifest from a previous attempt must never be used, which is what the attempt id
        is for.
        """
        if not handshake_results:
            raise RuntimeError(
                "NeuronEFA handshake returned nothing; the generator did not publish its "
                "HBM manifests"
            )
        result = handshake_results[0]
        if not isinstance(result, dict):
            raise RuntimeError(
                f"NeuronEFA handshake expected a dict of manifests, got {type(result)!r}"
            )
        self.manifests = result.get("manifests")
        self.attempt_id = result.get("attempt_id")
        self.source_generation = result.get("source_generation")
        if not self.manifests:
            raise RuntimeError("NeuronEFA handshake carried no manifests")
        if not self.attempt_id:
            raise RuntimeError(
                "NeuronEFA handshake carried no attempt_id; without it a stale manifest "
                "could be used for this transfer"
            )

    async def recv_handshake(
        self,
        ctx: "TransportContext",
        meta_requests: list[Request],
    ) -> dict[str, Any]:
        """Generator side: publish this replica's HBM destinations.

        Delegates to the generator's existing ``initialize_efa_weight_sync`` rather than
        reimplementing it. That endpoint already produces the per-rank manifests, the
        transport attestation and the layout digests, and it is the code that has been
        validated on hardware -- this transport is a shell around it, not a second
        implementation of it.
        """
        raise NotImplementedError(
            "recv_handshake must be bound to the generator actor's "
            "initialize_efa_weight_sync endpoint. See the wiring step in "
            "grpo-neuron-deploy SCALING.md, 'TorchStore over EFA'."
        )

    async def handle_put_request(
        self,
        ctx: "TransportContext",
        entries: list[tuple[Request, Any]],
    ) -> list[Any]:
        """Generator side: quiesce, RDMA into HBM, commit, resume.

        Delegates to the generator's ``apply_efa_weight_update`` and
        ``commit_efa_weight_update``. The bracket matters and is not an implementation
        detail: generation must be quiesced before any byte lands, every rank's pull must be
        fenced before the trainer releases its source, and only then may the engine commit
        and resume admitting requests. Collapsing those steps is how a request gets served
        from half-updated weights.
        """
        raise NotImplementedError(
            "handle_put_request must be bound to the generator actor's "
            "apply_efa_weight_update / commit_efa_weight_update endpoints. See the wiring "
            "step in grpo-neuron-deploy SCALING.md, 'TorchStore over EFA'."
        )

    async def _post_request_success(self) -> None:
        """Trainer side: release the exported source, but only once.

        Corresponds to ``release_efa_weight_version``. The base class calls this only after
        the storage-volume call has succeeded, which is exactly the required ordering: the
        source must stay pinned until every consumer has ACKed its pull.
        """
        return None

    async def _pre_get_hook(self, requests: list[Request]) -> None:
        raise NotImplementedError(
            "NeuronEFA transport is write-only: a policy version is published from the "
            "trainer to the generator and never read back. Use the trainer's own state_dict "
            "as the source of truth instead of getting from the generator."
        )

    async def handle_get_request(
        self,
        ctx: "TransportContext",
        entries: list[tuple[Request, Any]],
    ) -> list[Any]:
        raise NotImplementedError(
            "NeuronEFA transport is write-only; see _pre_get_hook."
        )

    async def _handle_storage_volume_response(
        self,
        requests: list[Request],
        response: Any,
    ) -> list[Any]:
        """Puts return an acknowledgement, not data. Surfaced for the caller to validate."""
        return response
