#pragma once

// Runtime builds share one library, so an index must mean the same thing in every kernel.
constant bool use_fp8_scales [[function_constant(30)]];
constant bool paged_cache_hnd [[function_constant(50)]];
