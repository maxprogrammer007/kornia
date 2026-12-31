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

from kornia import color

_OPS = {
    "rgb_to_xyz": color.rgb_to_xyz,
    "xyz_to_rgb": color.xyz_to_rgb,
    "rgb_to_yuv": color.rgb_to_yuv,
    "yuv_to_rgb": color.yuv_to_rgb,
    "rgb_to_lab": color.rgb_to_lab,
    "lab_to_rgb": color.lab_to_rgb,
    "rgb_to_luv": color.rgb_to_luv,
    "luv_to_rgb": color.luv_to_rgb,
    "raw_to_rgb": lambda x: color.raw_to_rgb(x[:, :1], color.CFA.BG),
}


@pytest.mark.applies_to(devices=("cuda",), reason="CUDA host synchronizations need a CUDA device")
@pytest.mark.parametrize("name", _OPS)
def test_color_constants_do_not_synchronize(name, device, dtype):
    # A constant built with torch.tensor(..., device=cuda) waits for every queued kernel. The profiler counts that wait,
    # which torch.cuda.set_sync_debug_mode does not report.
    image = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
    _OPS[name](image)
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        _OPS[name](image)
    waits = sum(event.count for event in prof.key_averages() if event.key == "cudaStreamSynchronize")
    assert waits == 0
