// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#include <array>
#include <cstring>
#include <cstdint>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

using Invoke = int32_t (*)(void*, const void*, uint64_t);
extern "C" int enqueue_dsl(Invoke invoke, const void* data) noexcept {
    try {
        // Copy metadata before returning to Python. Same-stream allocator ordering
        // keeps tensor storage available through this command.
        std::array<uint64_t, 33> frame;
        std::memcpy(frame.data(), data, sizeof(frame));
        auto stream = c10_npu::getCurrentNPUStream();
        at_npu::native::OpCommand::RunOpApiV2("ViduDsl", [invoke, frame, stream]() {
            return invoke(stream.stream(false), frame.data(), sizeof(frame));
        });
        return 0;
    } catch (...) {
        return -1;
    }
}
