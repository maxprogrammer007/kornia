# LICENSE HEADER MANAGED BY add-license-header
#
# Copyright 2018 Kornia Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import pytest
import torch

from kornia.feature import gftt_response, harris_response, hessian_response
from kornia.filters import sobel, spatial_gradient

_OPS = {
    "spatial_gradient_sobel": spatial_gradient,
    "spatial_gradient_sobel_raw": lambda x: spatial_gradient(x, normalized=False),
    "spatial_gradient_diff": lambda x: spatial_gradient(x, mode="diff"),
    "spatial_gradient_sobel_order2": lambda x: spatial_gradient(x, order=2),
    "spatial_gradient_diff_order2": lambda x: spatial_gradient(x, mode="diff", order=2),
    "sobel": sobel,
    "harris_response": harris_response,
    "gftt_response": gftt_response,
    "hessian_response": hessian_response,
}


@pytest.mark.applies_to(devices=("cuda",), reason="CUDA host synchronizations need a CUDA device")
@pytest.mark.parametrize("name", _OPS)
def test_gradient_kernels_do_not_synchronize(name, device, dtype):
    # A constant built with torch.tensor(..., device=cuda) waits for every queued kernel. The profiler counts that wait,
    # which torch.cuda.set_sync_debug_mode does not report.
    image = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
    _OPS[name](image)
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        _OPS[name](image)
    waits = sum(event.count for event in prof.key_averages() if event.key == "cudaStreamSynchronize")
    assert waits == 0
