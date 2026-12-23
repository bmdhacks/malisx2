/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * The smallest and largest of a draw's indices, read by the CPU. v7 needs
 * them when it records an indexed draw (index_range in
 * mali_jm_cmd_draw_v7.c).
 *
 * Index buffers are often in write-combined memory (azahar's stream
 * buffer), where every load goes to DRAM whatever its size, so what counts
 * is the number of loads and how many are in flight together. All loads
 * here are as wide as the list allows, and a list that is not a multiple of
 * that width ends with a load that overlaps the one before it: an index
 * read twice changes neither result.
 */

#ifndef MALI_INDEX_SCAN_H
#define MALI_INDEX_SCAN_H

#if defined(__aarch64__)

#include <arm_neon.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "util/macros.h"

struct mali_index_scan {
   uint8x16_t min, max;
};

static ALWAYS_INLINE void
mali_index_scan_add(struct mali_index_scan *s, uint8x16_t v, uint32_t size, bool restart)
{
   /* A restart index counts as 0 for the max. */
   if (size == 2) {
      const uint16x8_t x = vreinterpretq_u16_u8(v);
      const uint16x8_t y =
         restart ? vbicq_u16(x, vceqq_u16(x, vdupq_n_u16(UINT16_MAX))) : x;
      s->min = vreinterpretq_u8_u16(vminq_u16(vreinterpretq_u16_u8(s->min), x));
      s->max = vreinterpretq_u8_u16(vmaxq_u16(vreinterpretq_u16_u8(s->max), y));
   } else {
      const uint32x4_t x = vreinterpretq_u32_u8(v);
      const uint32x4_t y =
         restart ? vbicq_u32(x, vceqq_u32(x, vdupq_n_u32(UINT32_MAX))) : x;
      s->min = vreinterpretq_u8_u32(vminq_u32(vreinterpretq_u32_u8(s->min), x));
      s->max = vreinterpretq_u8_u32(vmaxq_u32(vreinterpretq_u32_u8(s->max), y));
   }
}

static ALWAYS_INLINE void
mali_index_scan_add2(struct mali_index_scan *s, uint8x16x2_t v, uint32_t size, bool restart)
{
   mali_index_scan_add(s, v.val[0], size, restart);
   mali_index_scan_add(s, v.val[1], size, restart);
}

/* 32 bytes with one LDP. GCC 11 makes two loads of two vld1q_u8, which
 * takes twice as long in write-combined memory. */
static ALWAYS_INLINE uint8x16x2_t
mali_index_scan_load(const uint8_t *p)
{
   uint8x16x2_t v;
   __asm__("ldp %q0, %q1, [%2]"
           : "=w"(v.val[0]), "=w"(v.val[1])
           : "r"(p), "m"(*(const uint8_t(*)[32])p));
   return v;
}

/*
 * Min and max of the n indices of size (2 or 4) bytes at p, restart
 * indices (all ones) left out of the max when restart is on. The min needs
 * no exclusion, a restart index being the largest value, so a list of
 * nothing but restart indices, or of nothing, comes out with min > max.
 */
static ALWAYS_INLINE void
mali_index_scan(const uint8_t *p, uint32_t n, uint32_t size, bool restart, uint32_t *min_out,
                uint32_t *max_out)
{
   const size_t bytes = (size_t)n * size;
   const uint8_t *const end = p + bytes;
   struct mali_index_scan s = {vdupq_n_u8(0xff), vdupq_n_u8(0)};

   /* 128 bytes at a time, all loaded before any is used. */
   for (bool first = true; end - p >= 128; first = false) {
      const uint8x16x2_t v[4] = {
         mali_index_scan_load(p),
         mali_index_scan_load(p + 32),
         mali_index_scan_load(p + 64),
         mali_index_scan_load(p + 96),
      };
      for (unsigned i = 0; i < 4; i++)
         mali_index_scan_add2(&s, v[i], size, restart);
      p += 128;
      /* Step back to a 32-byte boundary for the blocks after the first, by
       * whole indices: a buffer bound at an address that is not a multiple
       * of the index size is not valid, but it is read correctly. */
      if (first)
         p -= ((uintptr_t)p & 31) / size * size;
   }
   for (; end - p >= 32; p += 32)
      mali_index_scan_add2(&s, mali_index_scan_load(p), size, restart);

   if (p < end) {
      if (bytes >= 32) {
         mali_index_scan_add2(&s, mali_index_scan_load(end - 32), size, restart);
      } else if (bytes >= 16) {
         mali_index_scan_add(&s, vld1q_u8(p), size, restart);
         mali_index_scan_add(&s, vld1q_u8(end - 16), size, restart);
      } else if (bytes >= 8) {
         mali_index_scan_add(&s, vcombine_u8(vld1_u8(p), vld1_u8(end - 8)), size, restart);
      } else {
         for (; p < end; p += size)
            mali_index_scan_add(&s,
                                size == 2 ? vreinterpretq_u8_u16(vld1q_dup_u16((const uint16_t *)p))
                                          : vreinterpretq_u8_u32(vld1q_dup_u32((const uint32_t *)p)),
                                size, restart);
      }
   }

   if (size == 2) {
      *min_out = vminvq_u16(vreinterpretq_u16_u8(s.min));
      *max_out = vmaxvq_u16(vreinterpretq_u16_u8(s.max));
   } else {
      *min_out = vminvq_u32(vreinterpretq_u32_u8(s.min));
      *max_out = vmaxvq_u32(vreinterpretq_u32_u8(s.max));
   }
}

#endif /* __aarch64__ */

#endif /* MALI_INDEX_SCAN_H */
