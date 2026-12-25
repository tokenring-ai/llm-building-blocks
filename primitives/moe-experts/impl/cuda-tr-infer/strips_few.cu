// See strips_launch.h.
#include "strips_launch.h"

namespace moe_strips {
namespace {

// Warps a block: enough blocks times warps to keep the card's loads in flight.
template <int CODE, int MM>
void launch_few(const Run& r, const float* x) {
    const dim3 grid = r.of(ROWS);
    const long blocks = long(grid.x) * grid.y * grid.z;
    const auto go = [&](auto kernel, int warps) { moe_tr::launch(r.card, kernel, grid, warps * 32, 0, r.stream, r.work, x, r.plan, MM); };
    if (MM > 1 || blocks >= 4L * r.card.sms) go(few_picks<CODE, MM, 4, 4>, 4);
    else if (blocks >= 2L * r.card.sms) go(few_picks<CODE, MM, 8, 4>, 8);
    else go(few_picks<CODE, MM, 16, 4>, 16);
}
template <int CODE>
void one_or_more(const Run& r, const float* x) {
    if (r.plan.items) launch_few<CODE, AT_ONCE>(r, x);
    else launch_few<CODE, 1>(r, x);
}

}  // namespace

void few(const Run& r, int code, const float* x) {
    for_code(code, [&](auto c) { one_or_more<c.value>(r, x); });
}

}  // namespace moe_strips
