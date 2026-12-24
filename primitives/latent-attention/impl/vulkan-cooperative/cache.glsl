// The cache and the queries, for attend.comp and attend_plain.comp. attend.comp reads the cache in pieces of 16 bytes,
// attend_plain.comp in words: the buffers must be readable up to the next multiple of that.
const uint F32 = 0, F16 = 1, BF16 = 2;

layout(constant_id = 0) const uint CACHE = 1;
layout(constant_id = 1) const uint LATENT = 512;
layout(constant_id = 2) const uint ROPE = 64;
layout(constant_id = 3) const bool LISTS = false;  // `indexed`: a workgroup has queries of one token only

layout(push_constant) uniform Push {
    uint m, n, heads;
    uint k;       // `indexed`: entries of a list
    uint piece;   // rows (entries) in a piece
    uint pieces;
    float scale;  // times log2(e): the logits count in powers of two
} p;

layout(set = 0, binding = 0) readonly buffer QueryLatent { float ql[]; };   // [m][heads][LATENT]
layout(set = 0, binding = 1) readonly buffer QueryRope { float qr[]; };     // [m][heads][ROPE]
layout(set = 0, binding = 2) readonly buffer Latents { uvec4 latents[]; };  // [n][LATENT]
layout(set = 0, binding = 2) readonly buffer LatentWords { uint latent_words[]; };  // the same bytes
layout(set = 0, binding = 3) readonly buffer Ropes { uvec4 ropes[]; };      // [n][ROPE]
layout(set = 0, binding = 3) readonly buffer RopeWords { uint rope_words[]; };
layout(set = 0, binding = 4) readonly buffer Lists { int idx[]; };          // [m][k]
layout(set = 0, binding = 5) writeonly buffer Result { float result[]; };   // [m][heads][LATENT]; of a piece: [pieces][m][heads][LATENT]
layout(set = 0, binding = 6) writeonly buffer Heads { vec2 heads[]; };      // [pieces][m][heads]: exponent, sum of the weights

const float NOTHING = -1e30;  // the exponent of a sum that has seen nothing yet
const float HIDDEN = -3e30;   // the logit of a row that a query does not read

// Queries are numbered head by head, token by token; for lists within the token gl_WorkGroupID.z.
uint queries() { return LISTS ? p.heads : p.m * p.heads; }
uint token_of(uint query) { return LISTS ? gl_WorkGroupID.z : query / p.heads; }
uint output_of(uint query) { return LISTS ? gl_WorkGroupID.z * p.heads + query : query; }
uint rows_of(uint query) { return LISTS ? p.k : p.n - p.m + query / p.heads + 1; }  // rows or entries of the list
int entry(uint i) { return idx[gl_WorkGroupID.z * p.k + i]; }

float power(float e) { return uintBitsToFloat(uint(int(max(e, -127.0)) + 127) << 23); }  // 2^e for e <= 127, 0 below 2^-126
