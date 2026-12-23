/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * Query commands on the job manager (v7 and v9): vkCmdResetQueryPool,
 * vkCmdWriteTimestamp2 (vkCmdWriteTimestamp calls it), and the occlusion
 * queries' vkCmdBeginQuery and vkCmdEndQuery. The pool object and the host
 * reads are in mali_query.c.
 * ARMSX2 turns GPU timing on for any device whose name is not
 * "Mali-G615", so the G57 and G52 builds need the timestamp commands; the
 * G615 build has its own (mali_cmd_query.c).
 *
 * A query is 16 bytes of host-visible, uncached device memory: the value
 * System Timestamp writes at +0, an Immediate 64 availability flag at +8
 * (our own layout; nothing reads it but our own vkGetQueryPoolResults).
 * An occlusion query on v7 has one counter per shader core ID before its
 * availability flag (mali_query.h).
 * Both words are Write Value jobs with the header Barrier bit (the blob's
 * own query and timestamp jobs are the same two types, same bit).
 * mali_jm_measure_begin/end (timing_jm.c) use the identical pair for
 * MALISX2_MEASURE's timing regions; this file does not share code with
 * them beyond mali_jm_cmd_write_value, because a query's two jobs are not
 * a "region" (no CSV row, no handle to end later from a different call).
 */

#include "mali_cmd_state.h"

#include <string.h>

#include "vk_log.h"

#include "mali_query.h"

void
MALI_PER_ARCH(cmd_query_fence)(struct mali_cmd_buffer *cmd, bool before)
{
   /* The dispatches are transfers on the vtc slot. */
   if (before)
      mali_jm_cmd_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                          VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
   else
      mali_jm_cmd_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdResetQueryPool)(VkCommandBuffer commandBuffer, VkQueryPool _pool,
                                 uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(mali_query_pool, pool, _pool);

   if (!queryCount)
      return;

   /* A few queries (ARMSX2 resets two at a time): Write Value jobs, one per
    * counter and one for the availability word. */
   if ((uint64_t)queryCount * (pool->val_count + 1) <= 2 * MALI_QUERY_RESET_JOBS_MAX) {
      /* Fragment jobs publish occlusion query availability. Resetting
       * on the ordinary vtc chain could run ahead of that publication.
       * Give the small reset the same dependencies as the bulk fill.
       * Timestamps written by fragment work can be overtaken the same way.
       * They keep the cheaper order: when ARMSX2 times the GPU it resets two
       * in each command buffer, and the dependencies would hold up its
       * vertex work. */
      const bool occlusion = pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION;
      if (occlusion)
         MALI_PER_ARCH(cmd_query_fence)(cmd, true);
      struct mali_jm_chain *c = occlusion ? mali_jm_cmd_vtc_transfer(cmd) :
                                            mali_jm_cmd_vtc_value(cmd);
      if (!c)
         return;
      for (uint32_t i = 0; i < queryCount; i++) {
         for (uint32_t k = 0; k < pool->val_count; k++) {
            const uint64_t addr = mali_query_val_va(pool, firstQuery + i) + (uint64_t)k * 8;
            if (!mali_jm_cmd_write_value(cmd, c, MALI_WRITE_VALUE_TYPE_ZERO, addr, 0, true))
               return;
         }
         if (!mali_jm_cmd_write_value(cmd, c, MALI_WRITE_VALUE_TYPE_ZERO,
                                      mali_query_avail_va(pool, firstQuery + i), 0, true))
            return;
      }
      if (occlusion)
         MALI_PER_ARCH(cmd_query_fence)(cmd, false);
      return;
   }

   /* Many (a pool of thousands is reset whole): one fill over the slots
    * (counters, availability word and padding alike: val_stride is the
    * slot), after whatever earlier work wrote them and before whatever uses
    * them next. */
   MALI_PER_ARCH(cmd_query_fence)(cmd, true);
   MALI_PER_ARCH(cmd_fill_addr)(cmd, mali_query_val_va(pool, firstQuery),
                                (uint64_t)queryCount * pool->val_stride, 0);
   MALI_PER_ARCH(cmd_query_fence)(cmd, false);
}

/*
 * Multiview: a query used inside a pass with a view mask takes one query per
 * view, from `query` on (Vulkan, "Multiview queries"). How the result is
 * spread over them is up to the implementation as long as they sum to it:
 * here the first query counts every view and the others read 0, and a
 * timestamp is written into every one of them.
 */
static inline uint32_t
query_views(const struct mali_cmd_buffer *cmd)
{
   const struct mali_render_state *r = &cmd->gfx.render;
   return r->active && r->desc.view_mask ? util_bitcount(r->desc.view_mask) : 1;
}

/*
 * Where a timestamp goes (Arm's G57 driver places them the same way):
 *
 *  - top of pipe and the vertex, tessellation, geometry and compute
 *    stages: a job in the vtc chain behind the jobs recorded so far
 *    (inside a render pass, behind its draws so far). Top of pipe waits
 *    for nothing else;
 *  - any stage with fragment work in it (the fragment stages, bottom of
 *    pipe, all commands, all graphics, transfers, host), outside a render
 *    pass: a job on the fragment chain, behind the fragment work so far.
 *    The batch's fragment atom starts after its vtc atom, so the stamp
 *    waits for every earlier job;
 *  - the same stages inside a render pass: after the pass's fragment
 *    jobs, which are written when the pass ends (cmd_oq_pass_end). On the
 *    fragment chain in the middle of the pass the stamp would land in
 *    front of them: an application timing its passes would read each
 *    pass's begin and end as one point.
 *
 * A stamp on the fragment chain also waits for vtc work recorded after it
 * in the same batch. When a pass's Fragment job is ahead of it in its
 * fragment atom that changes nothing: that job waits for all of the vtc
 * atom too, and the stamp reads its end. A stamp with no Fragment job
 * ahead of it (at the start of a command buffer, after compute work) reads
 * late by that vtc work. Arm's driver gives such a stamp an atom of its
 * own; ending the batch there would do the same, but ARMSX2's frame starts
 * with such a stamp, and the extra vtc atom it made for the uploads that
 * follow cost 0.5 % of frame time on the G57 at 2x. A batch with no vtc
 * chain of its own waits for the newest vtc atom (frag_after_vtc).
 */
static bool
stage_on_vtc(VkPipelineStageFlags2 stage)
{
   const VkPipelineStageFlags2 vtc =
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
      VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT;
   return !(stage & ~vtc);
}

/* The two Write Value jobs of one timestamp: the value, then its
 * availability word, each behind every earlier job of the chain. */
static bool
stamp(struct mali_cmd_buffer *cmd, struct mali_jm_chain *c, uint64_t val, uint64_t avail)
{
   return mali_jm_cmd_write_value(cmd, c, MALI_WRITE_VALUE_TYPE_SYSTEM_TIMESTAMP, val, 0, true) &&
          mali_jm_cmd_write_value(cmd, c, MALI_WRITE_VALUE_TYPE_IMMEDIATE_64, avail, 1, true);
}

/* After a stamp on the fragment chain (see above). */
static void
stamp_frag_done(struct mali_cmd_buffer *cmd)
{
   if (!cmd->jm.cur.vtc.jobs)
      cmd->jm.cur.frag_after_vtc = true;
}

/* The stage is a 64-bit mask (VK_KHR_synchronization2): the stages that
 * only exist in it (copy, blit, index input, pre-rasterization shaders, ...)
 * pick the chain like the 32-bit ones do. */
VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdWriteTimestamp2)(VkCommandBuffer commandBuffer, VkPipelineStageFlags2 stage,
                                  VkQueryPool _pool, uint32_t query)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(mali_query_pool, pool, _pool);
   const struct mali_render_state *r = &cmd->gfx.render;
   const uint32_t views = query_views(cmd);

   if (stage_on_vtc(stage)) {
      /* Inside a pass that tiles already: its chain (the batch may not
       * close inside it); else the open batch's. */
      struct mali_jm_chain *c =
         r->active && r->tiler ? mali_jm_cmd_pass_vtc(cmd) : mali_jm_cmd_vtc_value(cmd);
      for (uint32_t v = 0; c && v < views; v++) {
         if (!stamp(cmd, c, mali_query_val_va(pool, query + v), mali_query_avail_va(pool, query + v)))
            return;
      }
      return;
   }

   if (r->active) {
      /* Written at the end of the pass (cmd_oq_pass_end); the value word's
       * address is 8-byte aligned, bit 0 marks it. */
      uint64_t *slot = util_dynarray_grow(&cmd->jm.oq_done, uint64_t, 2 * views);
      if (!slot) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      for (uint32_t v = 0; v < views; v++) {
         slot[2 * v] = mali_query_val_va(pool, query + v) | 1;
         slot[2 * v + 1] = mali_query_avail_va(pool, query + v);
      }
      return;
   }

   struct mali_jm_chain *c = mali_jm_cmd_frag(cmd, false);
   if (c && stamp(cmd, c, mali_query_val_va(pool, query), mali_query_avail_va(pool, query)))
      stamp_frag_done(cmd);
}

/* The 1.0 form. A VkPipelineStageFlagBits value is the same bits as the
 * low half of the 64-bit mask. */
VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdWriteTimestamp)(VkCommandBuffer commandBuffer, VkPipelineStageFlagBits pipelineStage,
                                 VkQueryPool pool, uint32_t query)
{
   MALI_PER_ARCH(CmdWriteTimestamp2)(commandBuffer, (VkPipelineStageFlags2)pipelineStage, pool,
                                     query);
}

/* ---------------------------------------------------------------------- */
/* Occlusion queries                                                       */

/*
 * The hardware counts. A draw's Draw descriptor names a counter (the
 * Occlusion pointer) and a mode (DCD Flags 0 on v9, the Draw descriptor's
 * Occlusion Query field on v7); the fragment job adds the samples that
 * passed to it, tile by tile, so the count is only final when the fragment
 * jobs of every pass that drew into the query have finished. On v7 the
 * hardware adds into the entry of the shader core that shaded the tile, so
 * a query has one counter per core ID and its result is their sum.
 *
 *  - Begin: Write Value jobs zero the counters (one job each), in the open
 *    batch's vtc chain. The batch's fragment atom starts after its vtc
 *    atom, so the counters are zero before any fragment job can add to
 *    them. The draws that follow carry the counters (MALI_GFX_DIRTY_OQ).
 *  - End: the draws stop carrying them, and the availability word is set by
 *    a Write Value job with the Barrier bit on the fragment chain, behind
 *    the fragment jobs recorded so far: the barrier makes it start when
 *    they are done, and it is in the same atom as they are or in a later
 *    one of the fragment slot, which runs after them. The counters and the
 *    availability word are in one slot (one cache line with one counter,
 *    mali_query.h), and the cache clean at the end of the atom publishes
 *    them all together.
 *
 *    When the query ends inside a render pass, the pass's fragment jobs
 *    do not exist yet (the pass writes them when it ends), so the word is
 *    set at the end of the pass (cmd_oq_pass_end), after them. A query
 *    that ends outside a pass is set at once, behind the fragment jobs of
 *    the passes it spanned.
 */

void
MALI_PER_ARCH(cmd_oq_pass_end)(struct mali_cmd_buffer *cmd)
{
   if (likely(!util_dynarray_num_elements(&cmd->jm.oq_done, uint64_t)))
      return;
   struct mali_jm_chain *c = mali_jm_cmd_frag(cmd, false);
   const uint64_t *a = util_dynarray_begin(&cmd->jm.oq_done);
   const unsigned n = util_dynarray_num_elements(&cmd->jm.oq_done, uint64_t);
   bool ok = c != NULL, ts = false;
   for (unsigned i = 0; ok && i < n; i++) {
      if (a[i] & 1) {
         /* A timestamp written inside the pass (CmdWriteTimestamp2). */
         ts = true;
         ok = i + 1 < n && stamp(cmd, c, a[i] & ~1ull, a[i + 1]);
         i++;
      } else {
         ok = mali_jm_cmd_write_value(cmd, c, MALI_WRITE_VALUE_TYPE_IMMEDIATE_64, a[i], 1, true);
      }
   }
   util_dynarray_clear(&cmd->jm.oq_done);
   if (ok && ts)
      stamp_frag_done(cmd);
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdBeginQuery)(VkCommandBuffer commandBuffer, VkQueryPool _pool, uint32_t query,
                             VkQueryControlFlags flags)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(mali_query_pool, pool, _pool);
   struct mali_gfx_draw_state *d = &cmd->gfx.draw;

   if (pool->vk.query_type != VK_QUERY_TYPE_OCCLUSION)
      return;

   /* The pass's vtc chain once it tiles (the batch may not close inside
    * it), else the open batch's. */
   const uint64_t counter = mali_query_val_va(pool, query);
   struct mali_jm_chain *c = cmd->gfx.render.active && cmd->gfx.render.tiler
                                ? mali_jm_cmd_pass_vtc(cmd)
                                : mali_jm_cmd_vtc_value(cmd);
   if (!c)
      return;
   /* No Barrier bit: nothing in the chain reads or writes the counter, and
    * a barrier here would hold the pass's tiling back until every draw
    * before it was done. One job per counter (one on v9, one per shader
    * core ID on v7). */
   for (uint32_t k = 0; k < pool->val_count; k++) {
      if (!mali_jm_cmd_write_value(cmd, c, MALI_WRITE_VALUE_TYPE_ZERO, counter + (uint64_t)k * 8, 0,
                                   false))
         return;
   }
   /* Multiview: the other views' queries read 0 (query_views). */
   const uint32_t views = query_views(cmd);
   for (uint32_t v = 1; v < views; v++) {
      for (uint32_t k = 0; k < pool->val_count; k++) {
         if (!mali_jm_cmd_write_value(cmd, c, MALI_WRITE_VALUE_TYPE_ZERO,
                                      mali_query_val_va(pool, query + v) + (uint64_t)k * 8, 0,
                                      false))
            return;
      }
   }

   d->oq_addr = counter;
   d->oq_precise = flags & VK_QUERY_CONTROL_PRECISE_BIT;
   d->dirty |= MALI_GFX_DIRTY_OQ;
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdEndQuery)(VkCommandBuffer commandBuffer, VkQueryPool _pool, uint32_t query)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(mali_query_pool, pool, _pool);
   struct mali_gfx_draw_state *d = &cmd->gfx.draw;

   if (pool->vk.query_type != VK_QUERY_TYPE_OCCLUSION)
      return;

   d->oq_addr = 0;
   d->dirty |= MALI_GFX_DIRTY_OQ;

   const uint64_t avail = mali_query_avail_va(pool, query);
   if (cmd->gfx.render.active) {
      /* Multiview: every view's query becomes available (query_views). */
      const uint32_t views = query_views(cmd);
      uint64_t *slot = util_dynarray_grow(&cmd->jm.oq_done, uint64_t, views);
      if (!slot) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      for (uint32_t v = 0; v < views; v++)
         slot[v] = mali_query_avail_va(pool, query + v);
      return;
   }
   struct mali_jm_chain *c = mali_jm_cmd_frag(cmd, false);
   if (c)
      mali_jm_cmd_write_value(cmd, c, MALI_WRITE_VALUE_TYPE_IMMEDIATE_64, avail, 1, true);
}
