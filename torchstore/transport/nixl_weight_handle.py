# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NIXL as the byte mover of the GRPO live weight refit (trainer slab -> generator HBM).

The refit protocol (manifests, versions, quiesce, commit) is unchanged; only the transport
under it is swapped. It has two seams, both a few calls wide:

* trainer: ``EFAWeightExportSession(handle_factory=..., handle_releaser=...)`` -- turn a
  rank-local source slab into an opaque handle string. :class:`NixlSlabSource` registers the
  slab with a NIXL agent (LIBFABRIC/EFA, Neuron HBM as VRAM) and returns a short handle that
  names the agent, where to fetch its metadata, and the slab's device range.
* generator worker: ``capability() / copy_from_remote(tensor, handle, offset) /
  block_until_ready(tensors)``. :class:`NixlWeightTransport` queues every copy and issues ONE
  multi-descriptor READ per source in ``block_until_ready``, straight into the live parameter
  storage (in place: compiled graphs keep reading the same addresses).

Metadata moves over NIXL's own socket exchange (``fetch_remote_metadata``; no etcd), so the
handle stays far below the manifest's 4096-character string limit. Every agent therefore runs
NIXL's listen thread on a pod-local port (cluster-internal, no Service).

Registration happens once per storage and stays for the process lifetime: the trainer slab
must be persistent (``efa_release_source_slab_after_pull=False``), and generator parameters
never move. LIBFABRIC cannot reconnect to an agent it removed, so no remote agent is removed.
"""

from __future__ import annotations

import os
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

import torch

from torchstore.transport import neuron_memory

HANDLE_PREFIX = "nixl1"
_BACKEND = os.environ.get("TORCHSTORE_NIXL_BACKEND", "LIBFABRIC")
_TRAINER_BASE_PORT = int(os.environ.get("GRPO_NIXL_TRAINER_PORT", "26710"))
_GENERATOR_BASE_PORT = int(os.environ.get("GRPO_NIXL_GENERATOR_PORT", "26730"))
_METADATA_TIMEOUT_S = float(os.environ.get("GRPO_NIXL_METADATA_TIMEOUT_S", "120"))
_TRANSFER_TIMEOUT_S = float(os.environ.get("GRPO_NIXL_TRANSFER_TIMEOUT_S", "300"))
_VERIFY = os.environ.get("GRPO_NIXL_VERIFY", "0") == "1"


_DEFAULT_PREFIX = "/var/grpo/nixl/v1.5.2/opt/nvidia/nvda_nixl"


def _import_nixl() -> tuple[Any, Any] | None:
    """NIXL's API from either package name: a CUDA-free source build installs nixl_cu12."""
    for module in ("nixl._api", "nixl_cu12._api"):
        try:
            api = __import__(module, fromlist=["nixl_agent", "nixl_agent_config"])
        except ImportError:
            continue
        return api.nixl_agent, api.nixl_agent_config
    return None


def _load_nixl() -> tuple[Any, Any]:
    """Import NIXL; if this process was spawned without its env, load it from the prefix.

    A proc Monarch spawns into the other pod inherits the controller's PYTHONPATH and
    LD_LIBRARY_PATH, not the pod's, so fall back to the fixed build prefix: put its
    site-packages on sys.path and preload its libraries before the binding imports.
    """
    loaded = _import_nixl()
    if loaded is not None:
        return loaded
    import ctypes
    import glob
    import sys

    prefix = os.environ.get("GRPO_NIXL_PREFIX", _DEFAULT_PREFIX)
    libdir = os.path.join(prefix, "lib", "x86_64-linux-gnu")
    site = os.path.join(
        prefix,
        "lib",
        f"python{sys.version_info.major}.{sys.version_info.minor}",
        "site-packages",
    )
    if not os.path.isdir(site):
        raise ImportError(f"NIXL is not importable and {site} does not exist")
    os.environ.setdefault("NIXL_PLUGIN_DIR", os.path.join(libdir, "plugins"))
    for lib in sorted(glob.glob(os.path.join(libdir, "lib*.so*"))):
        try:
            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass  # a library whose own deps load later; the binding import decides
    sys.path.insert(0, site)
    loaded = _import_nixl()
    if loaded is None:
        raise ImportError(f"neither nixl nor nixl_cu12 imports from {site}")
    return loaded


def _device_va(tensor: torch.Tensor) -> int:
    """Neuron runtime address of ``tensor``'s first byte, on either Neuron runtime.

    torch-neuronx (trainer) exposes the NRT tensor capsule; its data_ptr() is not the device
    address. The lite XLA/PJRT runtime (vLLM-Neuron generator) has no capsule, and its
    data_ptr() IS the device address when NEURON_RT_MAP_HBM=1 (the same assumption the native
    EFA library makes on the generator side).
    """
    try:
        import torch_neuronx

        if hasattr(torch_neuronx, "_C") and hasattr(
            torch_neuronx._C, "_get_nrt_tensor_capsule"
        ):
            return neuron_memory.neuron_va(tensor)
    except ImportError:
        pass
    if os.environ.get("NEURON_RT_MAP_HBM") != "1":
        raise RuntimeError(
            "NIXL on the lite Neuron runtime needs NEURON_RT_MAP_HBM=1 "
            "(data_ptr() is the device address only then)"
        )
    return int(tensor.data_ptr())


def _local_ip() -> str:
    ip = os.environ.get("POD_IP")
    if ip:
        return ip
    return socket.gethostbyname(socket.gethostname())


def _local_rank_hint() -> int:
    for name in ("LOCAL_RANK", "RANK"):
        value = os.environ.get(name)
        if value is not None:
            return int(value)
    return 0


def _new_agent(prefix: str, port: int) -> Any:
    nixl_agent, nixl_agent_config = _load_nixl()
    name = f"{prefix}-{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    agent = nixl_agent(
        name,
        nixl_agent_config(
            enable_prog_thread=True,
            enable_listen_thread=True,
            listen_port=port,
            backends=[],
        ),
    )
    agent.create_backend(_BACKEND, {})
    return agent


@dataclass(frozen=True)
class SlabHandle:
    agent: str
    ip: str
    port: int
    va: int
    dev: int
    nbytes: int

    def encode(self) -> str:
        return ";".join(
            (
                HANDLE_PREFIX,
                self.agent,
                self.ip,
                str(self.port),
                str(self.va),
                str(self.dev),
                str(self.nbytes),
            )
        )

    @classmethod
    def decode(cls, handle: str) -> "SlabHandle":
        parts = handle.split(";")
        if len(parts) != 7 or parts[0] != HANDLE_PREFIX:
            raise ValueError(f"not a {HANDLE_PREFIX} handle: {handle[:80]!r}")
        _, agent, ip, port, va, dev, nbytes = parts
        return cls(agent, ip, int(port), int(va), int(dev), int(nbytes))


def is_nixl_handle(handle: str) -> bool:
    return isinstance(handle, str) and handle.startswith(HANDLE_PREFIX + ";")


class NixlSlabSource:
    """Trainer side: one NIXL agent per process; each slab registered once.

    ``handle_factory(slab)`` and ``handle_releaser(slab)`` plug into EFAWeightExportSession.
    Release does not deregister: a generator may hold the slab's metadata, and a slab is
    persistent across versions on this path anyway.
    """

    _lock = threading.Lock()
    _instance: "NixlSlabSource | None" = None

    def __init__(self, port: int | None = None) -> None:
        self.port = port if port is not None else _TRAINER_BASE_PORT + _local_rank_hint()
        self.agent = _new_agent("grpo-trainer", self.port)
        self.ip = _local_ip()
        self._handles: dict[tuple[int, int], str] = {}

    @classmethod
    def get(cls) -> "NixlSlabSource":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def handle_factory(self, slab: torch.Tensor) -> str:
        if not slab.is_contiguous() or slab.storage_offset() != 0:
            raise ValueError("NIXL source slab must be contiguous at storage offset 0")
        va = _device_va(slab)
        key = (va, slab.nbytes)
        handle = self._handles.get(key)
        if handle is None:
            dev = neuron_memory.neuron_device_id(slab)
            self.agent.register_memory(
                self.agent.get_reg_descs([(va, slab.nbytes, dev, "")], "VRAM"),
                backends=[_BACKEND],
            )
            handle = SlabHandle(
                self.agent.name, self.ip, self.port, va, dev, slab.nbytes
            ).encode()
            self._handles[key] = handle
        return handle

    def handle_releaser(self, slab: torch.Tensor) -> None:
        # Registered memory stays registered (see class docstring); nothing to free here.
        return None


class NixlWeightTransport:
    """Generator side: vLLM-Neuron's live-refit transport protocol over NIXL READs."""

    def __init__(self, port: int | None = None) -> None:
        self._port = port
        self._agent: Any | None = None
        self._known: set[str] = set()
        self._registered: set[tuple[int, int]] = set()
        self._pending: list[tuple[torch.Tensor, SlabHandle, int]] = []
        self._host: dict[SlabHandle, torch.Tensor] = {}
        self.last_report: dict[str, Any] = {}

    def capability(self) -> None:
        if self._agent is None:
            port = (
                self._port
                if self._port is not None
                else _GENERATOR_BASE_PORT + _local_rank_hint()
            )
            self._agent = _new_agent("grpo-generator", port)

    def copy_from_remote(
        self, tensor: Any, handle: str, remote_offset: int = 0
    ) -> None:
        if not isinstance(tensor, torch.Tensor) or not tensor.is_contiguous():
            raise ValueError("destination must be a contiguous torch.Tensor")
        source = SlabHandle.decode(handle)
        if remote_offset < 0 or remote_offset + tensor.nbytes > source.nbytes:
            raise ValueError(
                f"remote range [{remote_offset}, {remote_offset + tensor.nbytes}) "
                f"outside the {source.nbytes} B source slab"
            )
        self._pending.append((tensor, source, int(remote_offset)))

    def _connect(self, source: SlabHandle) -> None:
        if source.agent in self._known:
            return
        agent = self._agent
        agent.fetch_remote_metadata(source.agent, source.ip, source.port)
        deadline = time.monotonic() + _METADATA_TIMEOUT_S
        while not agent.check_remote_metadata(source.agent):
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"NIXL metadata of {source.agent} at {source.ip}:{source.port} "
                    f"not received in {_METADATA_TIMEOUT_S:.0f} s"
                )
            time.sleep(0.01)
        self._known.add(source.agent)

    def _register(self, tensors: list[torch.Tensor]) -> list[tuple[int, int, int]]:
        regions = []
        new = []
        for t in tensors:
            entry = (_device_va(t), t.nbytes, neuron_memory.neuron_device_id(t))
            regions.append(entry)
            if (entry[0], entry[1]) not in self._registered:
                new.append(entry)
                self._registered.add((entry[0], entry[1]))
        if new:
            self._agent.register_memory(
                self._agent.get_reg_descs([(a, n, d, "") for a, n, d in new], "VRAM"),
                backends=[_BACKEND],
            )
        return regions

    def block_until_ready(self, tensors: list[Any]) -> None:
        pending, self._pending = self._pending, []
        if not pending:
            return
        self.capability()
        agent = self._agent
        t0 = time.perf_counter()
        by_source: dict[SlabHandle, list[tuple[torch.Tensor, int]]] = {}
        for tensor, source, offset in pending:
            by_source.setdefault(source, []).append((tensor, offset))
        handles = []
        nbytes = 0
        try:
            for source, items in by_source.items():
                self._connect(source)
                local = self._register([t for t, _ in items])
                remote = [
                    (source.va + offset, t.nbytes, source.dev) for t, offset in items
                ]
                nbytes += sum(t.nbytes for t, _ in items)
                h = agent.initialize_xfer(
                    "READ",
                    agent.get_xfer_descs(local, "VRAM"),
                    agent.get_xfer_descs(remote, "VRAM"),
                    source.agent,
                )
                if agent.transfer(h) == "ERR":
                    agent.release_xfer_handle(h)
                    raise RuntimeError(f"NIXL READ from {source.agent}: ERR")
                handles.append(h)
            t_posted = time.perf_counter()
            deadline = time.monotonic() + _TRANSFER_TIMEOUT_S
            for h in handles:
                state = agent.check_xfer_state(h)
                while state not in ("DONE", "ERR"):
                    if time.monotonic() > deadline:
                        raise TimeoutError("NIXL READ timed out")
                    state = agent.check_xfer_state(h)
                if state != "DONE":
                    raise RuntimeError(f"NIXL READ: {state}")
        finally:
            for h in handles:
                try:
                    agent.release_xfer_handle(h)
                except Exception:
                    pass
        t_done = time.perf_counter()
        verify = self._verify(by_source) if _VERIFY else None
        self.last_report = {
            "transport": "nixl",
            "backend": _BACKEND,
            "tensors": len(pending),
            "sources": len(by_source),
            "bytes": nbytes,
            "post_seconds": t_posted - t0,
            "seconds": t_done - t0,
            "gbps": nbytes / max(t_done - t0, 1e-9) / 1e9,
            "verify": verify,
        }

    def _verify(
        self, by_source: dict["SlabHandle", list[tuple[torch.Tensor, int]]]
    ) -> dict[str, Any]:
        """Gate 1: every destination tensor equals its source bytes, byte for byte.

        A second, independent READ brings the whole source slab into host memory; each live
        destination is copied to host and compared with its slab range. Off the timed path,
        opt-in (GRPO_NIXL_VERIFY=1), for debug runs.
        """
        import hashlib

        agent = self._agent
        t0 = time.perf_counter()
        checked = mismatched = 0
        first_bad: list[str] = []
        digest = hashlib.sha256()
        for source, items in by_source.items():
            host = self._host.get(source)
            if host is None:
                host = torch.empty(source.nbytes, dtype=torch.uint8)
                agent.register_memory(
                    agent.get_reg_descs([(host.data_ptr(), host.nbytes, 0, "")], "DRAM"),
                    backends=[_BACKEND],
                )
                self._host[source] = host
            h = agent.initialize_xfer(
                "READ",
                agent.get_xfer_descs([(host.data_ptr(), host.nbytes, 0)], "DRAM"),
                agent.get_xfer_descs([(source.va, source.nbytes, source.dev)], "VRAM"),
                source.agent,
            )
            try:
                if agent.transfer(h) == "ERR":
                    raise RuntimeError("NIXL verify READ: ERR")
                state = agent.check_xfer_state(h)
                while state not in ("DONE", "ERR"):
                    state = agent.check_xfer_state(h)
                if state != "DONE":
                    raise RuntimeError(f"NIXL verify READ: {state}")
            finally:
                agent.release_xfer_handle(h)
            for tensor, offset in items:
                live = tensor.detach().cpu().contiguous().view(-1).view(torch.uint8)
                ref = host[offset : offset + tensor.nbytes]
                checked += 1
                if not torch.equal(live, ref):
                    mismatched += 1
                    if len(first_bad) < 4:
                        first_bad.append(f"offset={offset} nbytes={tensor.nbytes}")
                digest.update(ref.numpy().tobytes())
        return {
            "checked": checked,
            "mismatched": mismatched,
            "first_bad": first_bad,
            "source_sha256": digest.hexdigest(),
            "seconds": time.perf_counter() - t0,
        }


def install_into_vllm_worker(worker: Any) -> dict[str, Any]:
    """collective_rpc target: make this vLLM-Neuron worker refit over NIXL.

    The model runner builds its transport lazily as ``_neuron_efa_weight_transport``; setting
    it first is the whole switch. Returns where the agent listens, for the log.
    """
    runner = getattr(worker, "model_runner", worker)
    rank = getattr(runner, "_tp_rank", None)
    if rank is None:
        rank = int(getattr(worker, "rank", _local_rank_hint()))
    transport = NixlWeightTransport(port=_GENERATOR_BASE_PORT + int(rank))
    transport.capability()
    runner._neuron_efa_weight_transport = transport
    return {"rank": int(rank), "agent": transport._agent.name, "port": transport._port}


def last_vllm_worker_report(worker: Any) -> dict[str, Any]:
    """collective_rpc target: the last NIXL READ's timings on this worker."""
    runner = getattr(worker, "model_runner", worker)
    transport = getattr(runner, "_neuron_efa_weight_transport", None)
    return dict(getattr(transport, "last_report", {}) or {})
