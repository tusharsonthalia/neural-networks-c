// Based on pcg random number generator (https://www.pcg-random.org)
// Licensed under Apache License 2.0 (NO WARRANTY, etc. see website)

#ifndef RNG_H
#define RNG_H

#include "types.h"
#include <math.h>

const f32 u32_max_inv = 1.0f / (f32)UINT32_MAX;

typedef struct {
    u64 state;
    u64 inc;
} RNG;

RNG* rng_create(u64 seed);
static inline void prng_seed_r(RNG *rng, u64 initstate, u64 initseq);
static inline u32 prng_rand_r(RNG *rng);
static inline f32 prng_randf_r(RNG *rng);
static inline f32 uniform_r(RNG *rng, f32 a, f32 b);
static inline f32 normal_r(RNG *rng, f32 mean, f32 stddev);
inline void rng_free(RNG *rng);

RNG* rng_create(u64 seed) {
    RNG *rng = malloc(sizeof(RNG));
    if (!rng) {
        printf("Error: unable to allocate memory for RNG\n");
        exit(1);
    }

    rng->state = 0x853c49e6748fea9bULL;
    rng->inc = 0xda3e39cb94b95bdbULL;

    u64 initstate = seed;
    u64 initseq = seed ^ 0xdeadbeefcafebabeULL;

    prng_seed_r(rng, initstate, initseq);

    return rng;
}

static inline void prng_seed_r(RNG *rng, const u64 initstate, const u64 initseq) {
    rng->state = 0U;
    rng->inc = (initseq << 1u) | 1u;
    prng_rand_r(rng);
    rng->state += initstate;
    prng_rand_r(rng);
}

static inline u32 prng_rand_r(RNG *rng) {
    const u64 oldstate = rng->state;
    rng->state = oldstate * 6364136223846793005ULL + rng->inc;
    const u32 xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
    const u32 rot = oldstate >> 59u;
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

static inline f32 prng_randf_r(RNG *rng) {
    return (f32)prng_rand_r(rng) * u32_max_inv;
}

static inline f32 uniform_r(RNG *rng, const f32 a, const f32 b) {
    return a + (b - a) * prng_randf_r(rng);
}

static inline f32 normal_r(RNG *rng, const f32 mean, const f32 stddev) {
    const f32 u1 = prng_randf_r(rng);
    const f32 u2 = prng_randf_r(rng);

    const f32 r = sqrtf(-2.0f * logf(u1));
    const f32 theta = 2.0f * 3.14159265358979323846f * u2;

    const f32 z0 = r * cosf(theta); // first normal

    return mean + stddev * z0;
}

inline void rng_free(RNG *rng) {
    free(rng);
}

#endif