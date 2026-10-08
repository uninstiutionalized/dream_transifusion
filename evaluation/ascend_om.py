"""Small ACL runner for fixed-shape CANN OM models.

This is intentionally limited to the DNSMOS evaluator: one float32 input and
the model's float32 outputs.  It avoids the ONNX Runtime CANN graph compiler,
which is currently unstable for the DNSMOS graphs on CANN 8.2.RC1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


class OmRunner:
    def __init__(self, model_path: str | Path, device_id: int = 0) -> None:
        import acl  # imported only inside an Ascend runtime

        self.acl = acl
        self.device_id = int(device_id)
        self.model_id = None
        self.desc = None
        self.context = None
        self._buffers = []
        self._datasets = []
        self._init(str(model_path))

    def _init(self, model_path: str) -> None:
        a = self.acl
        self._check(a.init(), "acl.init")
        self._check(a.rt.set_device(self.device_id), "acl.rt.set_device")
        self.context, ret = a.rt.create_context(self.device_id)
        self._check(ret, "acl.rt.create_context")
        if hasattr(a.rt, "set_context"):
            self._check(a.rt.set_context(self.context), "acl.rt.set_context")
        self.model_id, ret = a.mdl.load_from_file(model_path)
        self._check(ret, "acl.mdl.load")
        self.desc = a.mdl.create_desc()
        self._check(a.mdl.get_desc(self.desc, self.model_id), "acl.mdl.get_desc")
        if a.mdl.get_num_inputs(self.desc) != 1:
            raise RuntimeError("DNSMOS OM runner expects exactly one input")

    @staticmethod
    def _check(ret, name: str) -> None:
        # ACL APIs either return an integer or (value, integer).
        code = ret[-1] if isinstance(ret, tuple) else ret
        # ACL returns 100002 when a process calls acl.init more than once;
        # multiple OM runners intentionally share one ACL process.
        if int(code) != 0 and not (name == "acl.init" and int(code) == 100002):
            raise RuntimeError(f"{name} failed: {ret!r}")

    def __call__(self, array: np.ndarray) -> list[np.ndarray]:
        a = self.acl
        if hasattr(a.rt, "set_context"):
            self._check(a.rt.set_context(self.context), "acl.rt.set_context")
        x = np.ascontiguousarray(array, dtype=np.float32)
        nbytes = int(x.nbytes)
        dptr, ret = a.rt.malloc(nbytes, 0)
        self._check(ret, "acl.rt.malloc(input)")
        self._check(
            a.rt.memcpy(dptr, nbytes, a.util.numpy_to_ptr(x), nbytes, 1),
            "acl.rt.memcpy(H2D)",
        )
        inp = a.create_data_buffer(dptr, nbytes)
        ids = a.mdl.create_dataset()
        self._datasets.append(ids)
        self._check(a.mdl.add_dataset_buffer(ids, inp), "acl.mdl.add_dataset_buffer(input)")

        ods = a.mdl.create_dataset()
        self._datasets.append(ods)
        out_meta = []
        for i in range(a.mdl.get_num_outputs(self.desc)):
            size = int(a.mdl.get_output_size_by_index(self.desc, i))
            ptr, ret = a.rt.malloc(size, 0)
            self._check(ret, f"acl.rt.malloc(output {i})")
            buf = a.create_data_buffer(ptr, size)
            self._check(a.mdl.add_dataset_buffer(ods, buf), f"acl.mdl.add_dataset_buffer(output {i})")
            out_meta.append((ptr, size))
        self._check(a.mdl.execute(self.model_id, ids, ods), "acl.mdl.execute")
        outputs = []
        for ptr, size in out_meta:
            y = np.empty(size // 4, dtype=np.float32)
            self._check(
                a.rt.memcpy(a.util.numpy_to_ptr(y), size, ptr, size, 2),
                "acl.rt.memcpy(D2H)",
            )
            outputs.append(y)
            a.rt.free(ptr)
        a.rt.free(dptr)
        a.mdl.destroy_dataset(ids)
        a.mdl.destroy_dataset(ods)
        self._datasets = []
        return outputs

    def close(self) -> None:
        a = self.acl
        for ptr in self._buffers:
            try:
                a.rt.free(ptr)
            except Exception:
                pass
        self._buffers = []
        if self.desc is not None:
            a.mdl.destroy_desc(self.desc)
            self.desc = None
        if self.model_id is not None:
            a.mdl.unload(self.model_id)
            self.model_id = None
        if self.context is not None:
            a.rt.destroy_context(self.context)
            self.context = None
        try:
            a.rt.reset_device(self.device_id)
            a.finalize()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()
