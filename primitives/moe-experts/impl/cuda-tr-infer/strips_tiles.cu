// See strips_launch.h.
#include "strips_launch.h"

namespace moe_strips {

void tiles(const Run& r, int code, const float* x) {
    for_code(code, [&](auto c) {
        moe_tr::launch(r.card, tile_f32<c.value>, r.of(TILE_ROWS), THREADS, 2 * sizeof(ExactStage<(c.value <= 8)>), r.stream, r.work, x, r.plan, AT_ONCE);
    });
}

void tiles_f16(const Run& r, int code, const __half* x, const float* back) {
    for_code(code, [&](auto c) { moe_tr::launch(r.card, tile_f16<c.value>, r.of(TILE_ROWS), THREADS, 0, r.stream, r.work, x, back, r.plan); });
}

}  // namespace moe_strips
