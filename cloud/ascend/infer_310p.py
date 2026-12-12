# -*- coding: utf-8 -*-
"""昇腾 310P NPU 推理封装（tobacco_310p.om）。

环境：openEuler 24.03 aarch64，Ascend 310P3，CANN 9.1.0，pyACL(acl)
说明：onnx 已用 atc 转为 om：
    atc --model=tobacco.onnx --framework=5 --output=tobacco_310p \
        --input_format=NCHW --input_shape="input:1,3,512,512" \
        --soc_version=Ascend310P3 --log=error
注意：CANN 9.1 依赖 numpy 旧别名，运行前需 PYTHONPATH 注入 sitecustomize(long/ulong/...).
关键 API：create_data_buffer(size, flag) 两参；设备内存用 rt.malloc + update_data_buffer 绑定。
"""
import time

import acl
import numpy as np

MODEL = "/workspace/tobacco_310p.om"
MEM_HUGE_FIRST = 0
H2D = 1
D2H = 2


def _obj(r):
    return r[0] if isinstance(r, tuple) else r


class AscendInfer(object):
    def __init__(self, model_path=MODEL, device_id=0):
        acl.init()
        acl.rt.set_device(device_id)
        self.context = _obj(acl.rt.create_context(device_id))
        self.model_id = int(_obj(acl.mdl.load_from_file(model_path)))
        self.desc = _obj(acl.mdl.create_desc())
        acl.mdl.get_desc(self.desc, self.model_id)
        self.in_size = int(_obj(acl.mdl.get_input_size_by_index(self.desc, 0)))
        self.out_size = int(_obj(acl.mdl.get_output_size_by_index(self.desc, 0)))
        self.dev_in = int(_obj(acl.rt.malloc(self.in_size, MEM_HUGE_FIRST)))
        self.dev_out = int(_obj(acl.rt.malloc(self.out_size, MEM_HUGE_FIRST)))
        self.in_buf = acl.create_data_buffer(self.in_size, 0)
        acl.update_data_buffer(self.in_buf, self.dev_in, self.in_size)
        self.in_ds = _obj(acl.mdl.create_dataset())
        acl.mdl.add_dataset_buffer(self.in_ds, self.in_buf)
        self.out_buf = acl.create_data_buffer(self.out_size, 0)
        acl.update_data_buffer(self.out_buf, self.dev_out, self.out_size)
        self.out_ds = _obj(acl.mdl.create_dataset())
        acl.mdl.add_dataset_buffer(self.out_ds, self.out_buf)

    def run(self, x):
        """x: np.float32 CHW/ NCHW，返回 logits ndarray。"""
        x = np.ascontiguousarray(x.astype(np.float32))
        acl.rt.memcpy(self.dev_in, self.in_size, int(x.ctypes.data), self.in_size, H2D)
        acl.mdl.execute(self.model_id, self.in_ds, self.out_ds)
        out = np.zeros(self.out_size // 4, dtype=np.float32)
        acl.rt.memcpy(int(out.ctypes.data), self.out_size, self.dev_out, self.out_size, D2H)
        return out.reshape(1, 2, 512, 512)


if __name__ == "__main__":
    inf = AscendInfer()
    x = np.random.rand(1, 3, 512, 512).astype(np.float32)
    for _ in range(5):
        inf.run(x)
    N = 100
    t0 = time.time()
    for _ in range(N):
        inf.run(x)
    print("AVG_INFER_MS = %.3f (N=%d)" % ((time.time() - t0) / N * 1000, N))