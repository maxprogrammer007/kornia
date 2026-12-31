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

from kornia import enhance

_OPS = {
    "adjust_brightness": lambda x: enhance.adjust_brightness(x, 0.1),
    "adjust_contrast": lambda x: enhance.adjust_contrast(x, 0.5),
    "adjust_hue": lambda x: enhance.adjust_hue(x, 0.1),
    "adjust_saturation": lambda x: enhance.adjust_saturation(x, 0.5),
    "solarize": lambda x: enhance.solarize(x, 0.5, 0.1),
    "posterize": lambda x: enhance.posterize(x, 3),
}


@pytest.mark.applies_to(devices=("cuda",), reason="CUDA host synchronizations need a CUDA device")
@pytest.mark.parametrize("name", _OPS)
def test_numeric_parameters_do_not_synchronize(name, device, dtype):
    # A constant built with torch.tensor(..., device=cuda) waits for every queued kernel. The profiler counts that wait,
    # which torch.cuda.set_sync_debug_mode does not report.
    image = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
    _OPS[name](image)
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        _OPS[name](image)
    waits = sum(event.count for event in prof.key_averages() if event.key == "cudaStreamSynchronize")
    assert waits == 0
