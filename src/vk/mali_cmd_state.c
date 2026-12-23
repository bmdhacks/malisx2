/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * The command-buffer state both back halves keep the same way, out of
 * line (the per-draw builders are inline, in mali_cmd_state.h): graphics
 * pipeline binds and their dirty bits, vertex and index buffer binds, the
 * FAU block of a graphics-stage shader, the command buffer's TLS buffer,
 * and the pipeline, descriptor-set and push-constant entry points.
 */

#include "mali_cmd_state.h"

#include "vk_buffer.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_descriptor_update_template.h"
#include "vk_log.h"
#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"

#include "mali_arch.h"
#include "mali_memory.h"
#if PAN_ARCH >= 10
#include "mali_queue.h"
#endif

/* ---------------------------------------------------------------------- */
/* Binding                                                                 */

/*
 * The static states other than vertex input that the draws read, copied
 * into the command buffer's dynamic state the way the runtime's
 * vk_dynamic_graphics_state_copy does it (value, then the dirty and set
 * bits when it changed), for the few states that need it.
 */
static void
bind_static_state(struct vk_dynamic_graphics_state *dyn, const struct mali_graphics_pipeline *p,
                  uint32_t m)
{
   const struct vk_dynamic_graphics_state *src = &p->state;
#define MARK(STATE)                                                            \
   do {                                                                        \
      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_##STATE);                         \
      BITSET_SET(dyn->set, MESA_VK_DYNAMIC_##STATE);                           \
   } while (0)

   if (m & MALI_GFX_STATIC_VIEWPORTS) {
      const uint32_t n = src->vp.viewport_count;
      if (dyn->vp.viewport_count != n ||
          memcmp(dyn->vp.viewports, src->vp.viewports, n * sizeof(src->vp.viewports[0]))) {
         dyn->vp.viewport_count = n;
         memcpy(dyn->vp.viewports, src->vp.viewports, n * sizeof(src->vp.viewports[0]));
         MARK(VP_VIEWPORT_COUNT);
         MARK(VP_VIEWPORTS);
      }
   }
   if (m & MALI_GFX_STATIC_SCISSORS) {
      const uint32_t n = src->vp.scissor_count;
      if (dyn->vp.scissor_count != n ||
          memcmp(dyn->vp.scissors, src->vp.scissors, n * sizeof(src->vp.scissors[0]))) {
         dyn->vp.scissor_count = n;
         memcpy(dyn->vp.scissors, src->vp.scissors, n * sizeof(src->vp.scissors[0]));
         MARK(VP_SCISSOR_COUNT);
         MARK(VP_SCISSORS);
      }
   }
   if ((m & MALI_GFX_STATIC_BLEND_CONSTANTS) &&
       memcmp(dyn->cb.blend_constants, src->cb.blend_constants, sizeof(src->cb.blend_constants))) {
      memcpy(dyn->cb.blend_constants, src->cb.blend_constants, sizeof(src->cb.blend_constants));
      MARK(CB_BLEND_CONSTANTS);
   }
   /* These two from the bind block's copies: every ARMSX2 pipeline sets
    * them, and the full state is on cache lines a bind otherwise does not
    * touch. */
   if ((m & MALI_GFX_STATIC_LINE_WIDTH) && dyn->rs.line.width != p->bind.line_width) {
      dyn->rs.line.width = p->bind.line_width;
      MARK(RS_LINE_WIDTH);
   }
   if ((m & MALI_GFX_STATIC_IAL) && memcmp(&dyn->ial, &p->bind.ial, sizeof(p->bind.ial))) {
      dyn->ial = p->bind.ial;
      MARK(INPUT_ATTACHMENT_MAP);
   }
#undef MARK
}

/*
 * vkCmdBindPipeline for a graphics pipeline. A pipeline whose baked words
 * use no dynamic state (every ARMSX2 pipeline) does not go through the
 * runtime's copy of its whole static state: the draws read only vertex
 * input (pointed to), viewport, scissor, blend constants, line width and
 * the input attachment map (copied when the pipeline sets them). The
 * runtime's state is left stale for the rest, which nothing reads: a later
 * pipeline that repacks from dynamic state gets the full copy, and state
 * it leaves dynamic must be set again after its bind (Vulkan's rule for
 * state a bound pipeline had static).
 */
void
MALI_PER_ARCH(cmd_bind_graphics)(struct mali_cmd_buffer *cmd, struct mali_graphics_pipeline *p)
{
   struct mali_gfx_draw_state *d = &cmd->gfx.draw;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct mali_gfx_bind *bd = &p->bind;

   if (unlikely(bd->dynamic)) {
      vk_cmd_set_dynamic_graphics_state(&cmd->vk, &p->state);
      d->vi = dyn->vi;
      d->vi_strides = dyn->vi_binding_strides;
   } else {
      const uint32_t m = bd->static_mask;
      d->vi = (m & MALI_GFX_STATIC_VI) ? &p->vi : dyn->vi;
      d->vi_strides = (m & MALI_GFX_STATIC_STRIDES) ? p->state.vi_binding_strides
                                                     : dyn->vi_binding_strides;
      if (m & ~(MALI_GFX_STATIC_VI | MALI_GFX_STATIC_STRIDES))
         bind_static_state(dyn, p, m);
   }

   if (d->pipeline == p)
      return;
   d->pipeline = p;
   d->dirty |= MALI_GFX_DIRTY_PIPELINE | MALI_GFX_DIRTY_VS_FAU | MALI_GFX_DIRTY_FS_FAU |
               MALI_GFX_DIRTY_BLEND | MALI_GFX_DIRTY_ZSD;
   /* Tables whose inputs from the pipeline side did not change stay. */
   if (!bd->vs_srt_key || bd->vs_srt_key != d->vs_srt_key)
      d->dirty |= MALI_GFX_DIRTY_VS_SRT;
   if (!bd->fs_srt_key || bd->fs_srt_key != d->fs_srt_key)
      d->dirty |= MALI_GFX_DIRTY_FS_SRT;
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdBindVertexBuffers2)(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                                     uint32_t bindingCount, const VkBuffer *pBuffers,
                                     const VkDeviceSize *pOffsets, const VkDeviceSize *pSizes,
                                     const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   struct mali_gfx_draw_state *d = &cmd->gfx.draw;

   assert(firstBinding + bindingCount <= MALI_MAX_VBS);
   for (uint32_t i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(vk_buffer, buf, pBuffers[i]);
      const uint32_t b = firstBinding + i;
      if (!buf) {
         d->vb[b].addr = 0;
         d->vb[b].size = 0;
         continue;
      }
      d->vb[b].addr = vk_buffer_address(buf, pOffsets[i]);
      d->vb[b].size = vk_buffer_range(buf, pOffsets[i], pSizes ? pSizes[i] : VK_WHOLE_SIZE);
   }
   if (pStrides)
      vk_cmd_set_vertex_binding_strides(&cmd->vk, firstBinding, bindingCount, pStrides);
#if PAN_ARCH >= 9
   /* v9+: the attributes live in the VS table (v7 packs them per draw). */
   d->dirty |= MALI_GFX_DIRTY_VS_SRT;
#endif
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdBindIndexBuffer2KHR)(VkCommandBuffer commandBuffer, VkBuffer buffer,
                                      VkDeviceSize offset, VkDeviceSize size, VkIndexType indexType)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_buffer, buf, buffer);
   struct mali_gfx_draw_state *d = &cmd->gfx.draw;

   d->ib.index_size = vk_index_type_to_bytes(indexType);
   if (buf) {
      d->ib.addr = vk_buffer_address(buf, offset);
      d->ib.size = (uint32_t)MIN2(vk_buffer_range(buf, offset, size), UINT32_MAX);
   } else {
      /* No index buffer (maintenance6): every index reads as 0 under
       * nullDescriptor; without it only empty draws are valid. v10 and
       * later read indices against INDEX_BUFFER_SIZE, and 0 bytes reads
       * zeros from any address that is not 0 (as panvk). The job manager
       * has no index buffer size: its direct draws point at zeros in
       * command memory (mali_jm_zero_indices), and address 0 marks the
       * case. */
      d->ib.addr = PAN_ARCH >= 10 ? 0x1000 : 0;
      d->ib.size = 0;
   }
#if PAN_ARCH < 9
   /* v7 runs the vertex shader over the index range of an indexed draw,
    * which the v7 draw finds by reading the indices on the CPU
    * (mali_jm_cmd_draw_v7.c): the buffer's CPU view, NULL when there is
    * none, and then the draw is skipped and logged.
    *
    * A non-NULL CPU view is not enough to read it: the job manager places
    * every allocation in SAME_VA and maps it with the memory type's
    * protection, so a GPU-only type has a PROT_NONE view and a lazily
    * allocated one may not be mapped at all; reading either faults. Only a
    * host-visible, non-lazy, unprotected type is read. It may still be
    * host-cached and not host-coherent, and the driver does no
    * invalidation for a write the CPU did not make, so indices the GPU
    * wrote can come back stale; mali_jm_cmd_draw_v7.c says what that costs. */
   const struct mali_buffer *mb = buf ? container_of(buf, struct mali_buffer, vk) : NULL;
   const VkMemoryPropertyFlags mem_props = (mb && mb->mem) ? mb->mem->props : 0;
   const bool ib_cpu_readable =
      (mem_props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
      !(mem_props & (VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT |
                     VK_MEMORY_PROPERTY_PROTECTED_BIT));
   cmd->jm.draw.ib_cpu = (ib_cpu_readable && mb->mem->bo.cpu)
                            ? (const uint8_t *)mb->mem->bo.cpu + mb->mem_offset + offset
                            : NULL;
#endif
   d->dirty |= MALI_GFX_DIRTY_INDEX;
}

/* ---------------------------------------------------------------------- */
/* FAU                                                                     */

/* The dynamic offsets of s's FAU block, after its sysvals, push constants,
 * constants and pushed uniform-buffer words. */
static ALWAYS_INLINE void
gfx_fau_fill_dyn_offsets(const struct mali_shader *s, uint32_t total,
                         const struct mali_desc_state *desc, uint64_t *tmp)
{
#if PAN_ARCH >= 9
   /* The dynamic offsets the shader adds to its uniform buffer loads
    * (mali_shader.c lower_dyn_ubo_offsets), two to a word. */
   if (s->desc.dyn_off_mask) {
      uint32_t offs[2 * MALI_FAU_WORD_COUNT];
      unsigned k = 0;
      u_foreach_bit(i, s->desc.dyn_off_mask) {
         const uint32_t h = s->desc.dyn_bufs.map[i];
         offs[k++] = desc->dyn_offsets[MALI_COPY_DESC_HANDLE_SET(h)]
                                      [MALI_COPY_DESC_HANDLE_INDEX(h)];
      }
      if (k & 1)
         offs[k++] = 0;
      assert(s->fau.dyn_off_start + k / 2 <= total);
      memcpy(&tmp[s->fau.dyn_off_start], offs, k * sizeof(offs[0]));
   }
#endif
}

/* The block's last words: the dynamic offsets, then the shader's
 * immediates over whatever they share a word with. */
static ALWAYS_INLINE void
gfx_fau_fill_tail(const struct mali_shader *s, uint32_t total, const struct mali_desc_state *desc,
                  uint64_t *tmp)
{
   gfx_fau_fill_dyn_offsets(s, total, desc, tmp);
   pan_fau_foreach_imm(&s->info.fau, i) {
      bool hi = i & 1;
      unsigned idx = i / 2;
      assert(idx < total);
      tmp[idx] = (tmp[idx] & ((uint64_t)UINT32_MAX << (32 * !hi))) |
                 ((uint64_t)s->info.fau.words[i].constant << (32 * hi));
   }
}

/* The sysval word of the block's own address (common.push_uniforms). */
#define FAU_PUSH_UNIFORMS_WORD                                                 \
   (offsetof(struct mali_graphics_sysvals, common.push_uniforms) / MALI_FAU_WORD_SIZE)

/* The FAU block of s (total words) at out, whose GPU address is self.
 * Inlined into cmd_gfx_fau, which every draw runs. */
static ALWAYS_INLINE void
gfx_fau_fill(const struct mali_shader *s, uint32_t total, const void *sysvals, const void *push,
             uint32_t push_size, const struct mali_desc_state *desc, uint64_t self, void *out)
{
   /* The sysval words the shader reads, with the block's own address in
    * common.push_uniforms, then its push-constant words (zero past the
    * end of push). Read in place: this runs twice a draw. */
   uint64_t tmp[MALI_FAU_WORD_COUNT];
   unsigned n = 0, w;
   BITSET_FOREACH_SET(w, s->fau.used_sysvals, MALI_MAX_SYSVAL_FAUS) {
      tmp[n++] = w == FAU_PUSH_UNIFORMS_WORD ?
                    self :
                    mali_sysval_word(sysvals, sizeof(struct mali_graphics_sysvals), w);
   }
   const uint32_t push_len = MIN2(push_size, MALI_MAX_PUSH_CONST_FAUS * MALI_FAU_WORD_SIZE);
   BITSET_FOREACH_SET(w, s->fau.used_push_consts, MALI_MAX_PUSH_CONST_FAUS) {
      uint64_t v = 0;
      const uint32_t off = w * MALI_FAU_WORD_SIZE;
      if (off < push_len)
         memcpy(&v, (const uint8_t *)push + off, MIN2(push_len - off, sizeof(v)));
      tmp[n++] = v;
   }
   n += mali_shader_fau_consts(&s->fau, &tmp[n]);
   /* Pushed uniform-buffer words: zero here, copied in by the GPU
    * (mali_shader.h struct mali_shader_fau). */
   assert(!s->fau.ubo_push_count || n == s->fau.ubo_push_start);
   for (unsigned i = n; i < total; i++)
      tmp[i] = 0;
   gfx_fau_fill_tail(s, total, desc, tmp);

   memcpy(out, tmp, total * sizeof(tmp[0]));
}

/*
 * The same block inside vkCmdDrawRunARMSX2 (struct mali_draw_run_cache):
 * the shader's block as first built in the run, with every sysval word
 * read again from this draw's sysvals and the tail written again. The
 * push-constant, constant and pushed uniform-buffer words are the first
 * build's: no command of a run changes the push constants. False when the
 * run has no room for another shader; the caller then builds in full.
 */
static bool
run_fau_fill(struct mali_draw_run_cache *run, const struct mali_shader *s, uint32_t total,
             const void *sysvals, const void *push, uint32_t push_size,
             const struct mali_desc_state *desc, uint64_t self, void *out)
{
   struct mali_draw_run_fau *f = NULL;
   for (uint32_t i = 0; i < run->fau_count; i++) {
      if (run->fau[i].s == s) {
         f = &run->fau[i];
         break;
      }
   }
   if (!f) {
      unsigned imms = 0;
      pan_fau_foreach_imm(&s->info.fau, i)
         imms++;
      if (run->fau_count == MALI_DRAW_RUN_FAUS || imms > MALI_DRAW_RUN_IMMS)
         return false;
      f = &run->fau[run->fau_count++];
      f->s = s;
      f->sysval_count = 0;
      unsigned w;
      BITSET_FOREACH_SET(w, s->fau.used_sysvals, MALI_MAX_SYSVAL_FAUS)
         f->sysval_word[f->sysval_count++] = w;
      f->imm_count = 0;
      pan_fau_foreach_imm(&s->info.fau, i) {
         f->imm_half[f->imm_count] = i;
         f->imm_value[f->imm_count] = s->info.fau.words[i].constant;
         f->imm_count++;
      }
      gfx_fau_fill(s, total, sysvals, push, push_size, desc, self, f->words);
      memcpy(out, f->words, total * sizeof(f->words[0]));
      return true;
   }

   uint64_t tmp[MALI_FAU_WORD_COUNT];
   memcpy(tmp, f->words, total * sizeof(tmp[0]));
   for (uint32_t i = 0; i < f->sysval_count; i++) {
      const unsigned w = f->sysval_word[i];
      tmp[i] =
         w == FAU_PUSH_UNIFORMS_WORD ?
            self :
            mali_sysval_word(sysvals, sizeof(struct mali_graphics_sysvals), w);
   }
   gfx_fau_fill_dyn_offsets(s, total, desc, tmp);
   for (uint32_t i = 0; i < f->imm_count; i++) {
      const unsigned h = f->imm_half[i];
      memcpy((uint32_t *)&tmp[h / 2] + (h & 1), &f->imm_value[i], sizeof(uint32_t));
   }
   memcpy(out, tmp, total * sizeof(tmp[0]));
   return true;
}

uint64_t
MALI_PER_ARCH(cmd_gfx_fau)(struct mali_cmd_buffer *cmd, const struct mali_shader *s,
                           const void *sysvals, const void *push, uint32_t push_size)
{
   if (!s || !s->fau.total_count)
      return 0;

   const uint32_t total = s->fau.total_count;
   struct mali_ptr p = mali_cmd_alloc(cmd, total * 8, 16);
   if (!p.cpu)
      return 0;
   if (unlikely(cmd->gfx.draw.run) && push == cmd->push_constants &&
       run_fau_fill(cmd->gfx.draw.run, s, total, sysvals, push, push_size, &cmd->gfx.desc, p.gpu,
                    p.cpu))
      return p.gpu | ((uint64_t)total << 56);
   gfx_fau_fill(s, total, sysvals, push, push_size, &cmd->gfx.desc, p.gpu, p.cpu);
   return p.gpu | ((uint64_t)total << 56);
}

#if PAN_ARCH >= 10
void
MALI_PER_ARCH(gfx_fau_fill)(const struct mali_shader *s, const void *sysvals, const void *push,
                            uint32_t push_size, const struct mali_desc_state *desc, uint64_t self,
                            void *out)
{
   gfx_fau_fill(s, s->fau.total_count, sysvals, push, push_size, desc, self, out);
}
#endif

/* ---------------------------------------------------------------------- */
/* Thread-local storage                                                    */

/*
 * Shader TLS buffers come from a device pool and belong to one command
 * buffer at a time: from the pass or dispatch that first needs the size
 * class until the command buffer is reset, or, for a ONE_TIME_SUBMIT one,
 * until the work of the submit that ran it has finished
 * (cmd_tls_retire). So jobs of different command buffers, which may run
 * at the same time on different subqueues or queues, never share a stack
 * buffer, and command buffers an application keeps without resetting them
 * (RPCS3 keeps 512) hold none once their work is done: memory is bounded
 * by the submits in flight and MALI_TLS_FREE_MAX spares per class.
 */

/* The queue has passed b's submit. */
static bool
tls_buf_done(struct mali_device *dev, const struct mali_tls_buf *b)
{
   return MALI_PER_ARCH(queue_reached)(dev, b->req);
}

/* With slab_lock held: b goes back to its class's free list, or to the
 * kernel when the list is full. */
static void
tls_buf_put(struct mali_device *dev, struct mali_tls_buf *b)
{
   if (dev->tls_free_count[b->cls] < MALI_TLS_FREE_MAX) {
      list_add(&b->link, &dev->tls_free[b->cls]);
      dev->tls_free_count[b->cls]++;
      return;
   }
   mali_kbase_free(dev->kbase, &b->bo);
   free(b);
}

/* With slab_lock held: the retired buffers whose submits have finished go
 * back to the free lists. */
static void
tls_reap(struct mali_device *dev)
{
   list_for_each_entry_safe(struct mali_tls_buf, b, &dev->tls_retired, link) {
      if (!tls_buf_done(dev, b))
         continue;
      list_del(&b->link);
      tls_buf_put(dev, b);
   }
}

/* A buffer of class k for cmd, from the pool or the kernel. NULL on
 * failure. Bytes: the stride for every thread slot of every core
 * (pan_get_total_stack_size), with the slot count kbase says TLS must be
 * allocated for (THREAD_TLS_ALLOC, or the thread count when that register
 * reads 0: thread_props.tls_alloc, as Arm's driver sizes it) when it is
 * the larger. */
static struct mali_tls_buf *
tls_buf_get(struct mali_device *dev, unsigned k)
{
   simple_mtx_lock(&dev->slab_lock);
   if (list_is_empty(&dev->tls_free[k]) && !list_is_empty(&dev->tls_retired))
      tls_reap(dev);
   struct mali_tls_buf *b = NULL;
   if (!list_is_empty(&dev->tls_free[k])) {
      b = list_first_entry(&dev->tls_free[k], struct mali_tls_buf, link);
      list_del(&b->link);
      dev->tls_free_count[k]--;
   }
   simple_mtx_unlock(&dev->slab_lock);
   if (b)
      return b;

   b = calloc(1, sizeof(*b));
   if (!b)
      return NULL;
   const struct mali_kbase_gpu_props *props = &dev->kbase->props;
   const struct mali_thread_props tp = mali_thread_props(dev);
   /* The hardware indexes the buffer by TLS thread slot, and
    * THREAD_TLS_ALLOC (the slot count per core) may be larger than the
    * thread count, which it rounds up to a power of two. The kernel
    * reports 0 when the register does not exist; the thread count is then
    * the slot count (Mesa and kbase both fall back the same way). */
   const unsigned slots =
      MAX3(tp.max_threads_per_core, props->tls_alloc, props->thread_tls_alloc);
   /* TLS memory: GPU group 9. */
   const struct mali_kbase_alloc_info ai = {
      .size = (uint64_t)(16u << k) * slots * tp.core_id_range,
      .flags = mali_kbase_mem_same_va_policy(MALI_KBASE_FLAGS_TLS),
      .mem_class = MALI_KBASE_MEM_CLASS_INTERNAL_TLS,
   };
   if (mali_kbase_alloc(dev->kbase, &ai, &b->bo) != MALI_KBASE_SUCCESS) {
      free(b);
      return NULL;
   }
   b->cls = k;
   return b;
}

uint64_t
MALI_PER_ARCH(cmd_tls_buffer)(struct mali_cmd_buffer *cmd, uint32_t tls_size)
{
   /* Per thread: the next power of two of the size, at least 16 bytes. */
   unsigned per_thread = util_next_power_of_two(ALIGN_POT(tls_size, 16));
   if (per_thread > cmd->tls.size) {
      /* A buffer of this size class of the command buffer's own. Every
       * job that uses it gives its stride (mali_cmd_tls_size_field). A
       * command buffer whose need grows takes the next class's buffer for
       * its later jobs and keeps the smaller one for the earlier ones. */
      const unsigned k = util_logbase2(per_thread / 16);
      assert(k < MALI_TLS_CLASSES);
      struct mali_tls_buf *b = tls_buf_get(cmd->dev, k);
      if (!b) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return 0;
      }
      list_addtail(&b->link, &cmd->tls_bufs);
      cmd->tls.size = per_thread;
      cmd->tls.gpu = b->bo.gpu_va;
   }
   return cmd->tls.gpu;
}

void
MALI_PER_ARCH(cmd_tls_release)(struct mali_cmd_buffer *cmd)
{
   struct mali_device *dev = cmd->dev;
   simple_mtx_lock(&dev->slab_lock);
   list_for_each_entry_safe(struct mali_tls_buf, b, &cmd->tls_bufs, link) {
      list_del(&b->link);
      tls_buf_put(dev, b);
   }
   simple_mtx_unlock(&dev->slab_lock);
}

void
MALI_PER_ARCH(cmd_tls_retire)(struct mali_cmd_buffer *cmd, const uint64_t *req, unsigned n)
{
   struct mali_device *dev = cmd->dev;
   simple_mtx_lock(&dev->slab_lock);
   list_for_each_entry_safe(struct mali_tls_buf, b, &cmd->tls_bufs, link) {
      memset(b->req, 0, sizeof(b->req));
      memcpy(b->req, req, MIN2(n, ARRAY_SIZE(b->req)) * sizeof(*req));
      list_del(&b->link);
      list_addtail(&b->link, &dev->tls_retired);
   }
   simple_mtx_unlock(&dev->slab_lock);
}

/* ---------------------------------------------------------------------- */
/* Pipeline, descriptor-set and push-constant binds (both back halves)    */

void
MALI_PER_ARCH(cmd_bind_pipeline)(struct mali_cmd_buffer *cmd, struct vk_pipeline *pipeline)
{
   if (pipeline->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE)
      cmd->compute.shader = mali_compute_pipeline(pipeline)->cs;
   else if (pipeline->bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS)
      MALI_PER_ARCH(cmd_bind_graphics)(cmd, mali_graphics_pipeline(pipeline));
}

/* Replaces the runtime's vkCmdBindPipeline, which only calls through the
 * pipeline's ops to the same place. */
VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdBindPipeline)(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
                               VkPipeline _pipeline)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_pipeline, pipeline, _pipeline);
   assert(pipeline->bind_point == pipelineBindPoint);
   MALI_PER_ARCH(cmd_bind_pipeline)(cmd, pipeline);
}

/* The layout of set idx of a bind: the set's own, or the pipeline
 * layout's for a null set. */
static const struct mali_descriptor_set_layout *
bound_set_layout(const struct mali_descriptor_set *set, const struct vk_pipeline_layout *layout,
                 uint32_t idx)
{
   if (set)
      return set->layout;
   return layout && layout->set_layouts[idx] ? mali_descriptor_set_layout(layout->set_layouts[idx])
                                             : NULL;
}

#if PAN_ARCH >= 9
/*
 * A graphics bind, before cmd->gfx.desc takes it. A set that is not the one
 * already bound at its index dirties the tables of the stages that read it.
 * A dynamic offset that differs from the bound one is recorded per stage
 * for the table and for the FAU block: the draw rebuilds the table when
 * the offset is in the slot (a storage buffer, or a shader that keeps it
 * there) and the FAU block when the shader reads it from FAU
 * (mali_gfx_dynoff_dirty). So the usual constant-buffer rebind, the same
 * set at new offsets, rebuilds no table.
 */
static void
gfx_note_bind(struct mali_cmd_buffer *cmd, const VkBindDescriptorSetsInfoKHR *info,
              const struct vk_pipeline_layout *layout)
{
   struct mali_gfx_draw_state *d = &cmd->gfx.draw;
   const struct mali_desc_state *st = &cmd->gfx.desc;
   uint32_t dyn = 0;

   for (uint32_t i = 0; i < info->descriptorSetCount; i++) {
      const uint32_t idx = info->firstSet + i;
      VK_FROM_HANDLE(mali_descriptor_set, set, info->pDescriptorSets[i]);
      if (set != st->sets[idx] || !set) {
         d->vs_sets_dirty |= BITFIELD_BIT(idx);
         d->fs_sets_dirty |= BITFIELD_BIT(idx);
      }
      const struct mali_descriptor_set_layout *sl = bound_set_layout(set, layout, idx);
      const uint32_t count = sl ? sl->dyn_buf_count : 0;
      uint32_t changed = 0;
      for (uint32_t k = 0; k < count; k++, dyn++) {
         const uint32_t off = dyn < info->dynamicOffsetCount ? info->pDynamicOffsets[dyn] : 0;
         if (off != st->dyn_offsets[idx][k])
            changed |= BITFIELD_BIT(k);
      }
      if (changed) {
         for (unsigned s = 0; s < 2; s++) {
            d->dynoff_srt[s][idx] |= changed;
            d->dynoff_fau[s][idx] |= changed;
         }
         d->dynoff_pending = MALI_GFX_DYNOFF_VS_SRT | MALI_GFX_DYNOFF_FS_SRT |
                             MALI_GFX_DYNOFF_VS_FAU | MALI_GFX_DYNOFF_FS_FAU;
      }
   }
}
#endif

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdBindDescriptorSets2KHR)(VkCommandBuffer commandBuffer,
                                         const VkBindDescriptorSetsInfoKHR *info)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_pipeline_layout, layout, info->layout);

   struct mali_desc_state *states[2];
   unsigned n = 0;
   if (info->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      states[n++] = &cmd->compute.desc;
   if (info->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS)
      states[n++] = &cmd->gfx.desc;

   if (info->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
#if PAN_ARCH >= 9
      gfx_note_bind(cmd, info, layout);
#else
      /* The draw rebuilds a stage's table when it reads one of these. */
      const uint32_t sets = BITFIELD_RANGE(info->firstSet, info->descriptorSetCount);
      cmd->gfx.draw.vs_sets_dirty |= sets;
      cmd->gfx.draw.fs_sets_dirty |= sets;
#endif
   }

   for (unsigned s = 0; s < n; s++) {
      struct mali_desc_state *st = states[s];
      uint32_t dyn = 0;
      for (uint32_t i = 0; i < info->descriptorSetCount; i++) {
         uint32_t idx = info->firstSet + i;
         VK_FROM_HANDLE(mali_descriptor_set, set, info->pDescriptorSets[i]);
         assert(idx < MALI_MAX_SETS);
         st->sets[idx] = set;
         const struct mali_descriptor_set_layout *sl = bound_set_layout(set, layout, idx);
         uint32_t count = sl ? sl->dyn_buf_count : 0;
         for (uint32_t d = 0; d < count; d++) {
            st->dyn_offsets[idx][d] =
               dyn < info->dynamicOffsetCount ? info->pDynamicOffsets[dyn] : 0;
            dyn++;
         }
      }
   }
}

/* The Vulkan 1.0 entry point, straight to the one above (the runtime's
 * version goes through the dispatch table). */
VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdBindDescriptorSets)(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
                                     VkPipelineLayout layout, uint32_t firstSet,
                                     uint32_t descriptorSetCount, const VkDescriptorSet *pDescriptorSets,
                                     uint32_t dynamicOffsetCount, const uint32_t *pDynamicOffsets)
{
   const VkBindDescriptorSetsInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_KHR,
      .stageFlags = vk_shader_stages_from_bind_point(pipelineBindPoint),
      .layout = layout,
      .firstSet = firstSet,
      .descriptorSetCount = descriptorSetCount,
      .pDescriptorSets = pDescriptorSets,
      .dynamicOffsetCount = dynamicOffsetCount,
      .pDynamicOffsets = pDynamicOffsets,
   };
   MALI_PER_ARCH(CmdBindDescriptorSets2KHR)(commandBuffer, &info);
}

/*
 * A push descriptor set (VK_KHR_push_descriptor): a set whose storage is
 * the command buffer's, not a pool's. Pushing always allocates a fresh
 * block for the set's slots (mali_cmd_alloc, freed only when the command
 * buffer is reset), so a draw already recorded keeps reading the memory
 * its resource table pointed at even after a later push changes what is
 * bound at that set index.
 *
 * A binding the push does not mention carries over from the set's last
 * push in this command buffer: push[idx] is reused as the container across
 * pushes, so carrying forward is "this is still the same push, add to it"
 * when sets[idx] is still push[idx] and its layout has not changed; a real
 * vkCmdBindDescriptorSets at idx (which points sets[idx] elsewhere) or a
 * command buffer reset (which clears push[idx].layout) both make the next
 * push start over, from zeroed slots.
 *
 * The slots are written in the set's cached copy (struct mali_push_shadow:
 * set->cpu points there, set->gpu at the new block), which holds what the
 * previous push left, and push_end copies the finished set into the block.
 * Command memory is never read by the CPU.
 */
struct push_target {
   struct mali_descriptor_set *set;
   void *dst;                /* the new block's mapping; NULL: no slots */
   uint32_t size;
};

static bool
push_begin(struct mali_cmd_buffer *cmd, struct mali_desc_state *st, unsigned shadow_bp,
           const struct mali_descriptor_set_layout *layout, uint32_t idx,
           struct push_target *out)
{
   struct mali_descriptor_set *set = &st->push[idx];
   struct mali_push_shadow *sh = &cmd->push_shadow.s[shadow_bp][idx];
   bool carry = st->sets[idx] == set && set->layout == layout;
   const uint32_t size = layout->desc_count * MALI_DESCRIPTOR_SIZE;

   out->set = set;
   out->dst = NULL;
   out->size = size;
   if (size) {
      if (size > sh->size) {
         /* Only a new layout grows it, and a new layout carries nothing.
          * The kept layout pointer can still match: the pipeline layout
          * that held it may be destroyed while the command buffer records
          * (VK_KHR_maintenance4), and a new layout can then be created at
          * the same address. Whatever is carried then is what a new layout
          * leaves undefined anyway, but a larger one must start from
          * zeroed slots, not from a fresh allocation's contents. */
         carry = false;
         vk_free(&cmd->vk.pool->alloc, sh->data);
         sh->size = 0;
         sh->data = vk_alloc(&cmd->vk.pool->alloc, size, 16,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!sh->data) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return false;
         }
         sh->size = size;
      }
      struct mali_ptr p = mali_cmd_alloc(cmd, size, MALI_DESCRIPTOR_SIZE);
      if (!p.cpu) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      if (!carry)
         memset(sh->data, 0, size);
      set->cpu = sh->data;
#if PAN_ARCH < 9
      /* v7 fills a draw's tables from this copy. */
      set->host = sh->data;
#endif
      set->gpu = p.gpu;
      out->dst = p.cpu;
   } else {
      set->cpu = NULL;
      set->host = NULL;
      set->gpu = 0;
   }
   set->layout = layout;
   set->v7_null = cmd->dev->v7_null;
   set->desc_count = layout->desc_count;   /* push layouts have no variable count */
   set->variable_count = 0;
   st->sets[idx] = set;
   MALI_PER_ARCH(descriptor_set_init_fixed_slots)(set);
   return true;
}

static void
push_end(const struct push_target *t)
{
   if (t->dst)
      memcpy(t->dst, t->set->cpu, t->size);
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdPushDescriptorSet2KHR)(VkCommandBuffer commandBuffer,
                                        const VkPushDescriptorSetInfoKHR *info)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_pipeline_layout, layout, info->layout);

   assert(info->set < MALI_MAX_SETS);
   const struct mali_descriptor_set_layout *sl =
      mali_descriptor_set_layout(layout->set_layouts[info->set]);

   struct mali_desc_state *states[2];
   unsigned shadow_bp[2];
   unsigned n = 0;
   if (info->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      shadow_bp[n] = MALI_PUSH_SHADOW_COMPUTE;
      states[n++] = &cmd->compute.desc;
   }
   if (info->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
      shadow_bp[n] = MALI_PUSH_SHADOW_GFX;
      states[n++] = &cmd->gfx.desc;
   }

   if (info->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
      const uint32_t bit = BITFIELD_BIT(info->set);
      cmd->gfx.draw.vs_sets_dirty |= bit;
      cmd->gfx.draw.fs_sets_dirty |= bit;
   }

   for (unsigned s = 0; s < n; s++) {
      struct push_target t;
      if (!push_begin(cmd, states[s], shadow_bp[s], sl, info->set, &t))
         return;
      MALI_PER_ARCH(descriptor_set_write)(t.set, info->descriptorWriteCount,
                                          info->pDescriptorWrites);
      push_end(&t);
   }
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdPushDescriptorSetWithTemplate2KHR)(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetWithTemplateInfoKHR *info)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_pipeline_layout, layout, info->layout);
   VK_FROM_HANDLE(vk_descriptor_update_template, template, info->descriptorUpdateTemplate);

   assert(info->set < MALI_MAX_SETS);
   assert(template->bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS ||
          template->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE);
   const struct mali_descriptor_set_layout *sl =
      mali_descriptor_set_layout(layout->set_layouts[info->set]);

   const bool compute = template->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE;
   struct mali_desc_state *st = compute ? &cmd->compute.desc : &cmd->gfx.desc;

   if (template->bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      const uint32_t bit = BITFIELD_BIT(info->set);
      cmd->gfx.draw.vs_sets_dirty |= bit;
      cmd->gfx.draw.fs_sets_dirty |= bit;
   }

   struct push_target t;
   if (!push_begin(cmd, st, compute ? MALI_PUSH_SHADOW_COMPUTE : MALI_PUSH_SHADOW_GFX, sl,
                   info->set, &t))
      return;

   for (uint32_t i = 0; i < template->entry_count; i++) {
      const struct vk_descriptor_template_entry *e = &template->entries[i];
      const VkWriteDescriptorSet w = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = e->binding,
         .dstArrayElement = e->array_element,
         .descriptorCount = e->array_count,
         .descriptorType = e->type,
         /*
          * The template's stride need not match the Vulkan struct's, so
          * these can only be used for a one-element write (descriptorCount
          * 1); descriptor_set_write reads pImageInfo/pBufferInfo as
          * e->array_count-element arrays only for a plain
          * vkUpdateDescriptorSets call, never for a template, so writing
          * one element at a time here is required, not just simplest.
          */
      };
      for (uint32_t j = 0; j < e->array_count; j++) {
         const void *src = (const uint8_t *)info->pData + e->offset + (size_t)j * e->stride;
         VkWriteDescriptorSet w1 = w;
         w1.dstArrayElement = e->array_element + j;
         w1.descriptorCount = 1;
         switch (e->type) {
         case VK_DESCRIPTOR_TYPE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
            w1.pImageInfo = src;
            break;
         case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
            w1.pTexelBufferView = src;
            break;
         case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
            /* Push-descriptor layouts have no inline uniform blocks
             * ARMSX2 uses (mali_descriptor_set_layout.c); not reached by
             * anything this driver serves. */
            UNREACHABLE("inline uniform blocks are not pushed");
         default:
            w1.pBufferInfo = src;
            break;
         }
         MALI_PER_ARCH(descriptor_set_write)(t.set, 1, &w1);
      }
   }
   push_end(&t);
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdPushConstants2KHR)(VkCommandBuffer commandBuffer,
                                    const VkPushConstantsInfoKHR *info)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   assert(info->offset + info->size <= sizeof(cmd->push_constants));
   memcpy(cmd->push_constants + info->offset, info->pValues, info->size);
   cmd->gfx.draw.dirty |= MALI_GFX_DIRTY_VS_FAU | MALI_GFX_DIRTY_FS_FAU;
}

#if PAN_ARCH >= 9
/* ---------------------------------------------------------------------- */
/* vkCmdDrawRunARMSX2                                                      */

/*
 * malisx2's own command (the contract is in mali_vk.h). Each group goes
 * through the functions its ordinary calls reach, without the calls that
 * would change nothing:
 *
 *  - the pipeline is bound at the run's first group and when it differs
 *    from the group before (a bind of the bound pipeline copies its static
 *    state again, which nothing in a run changes);
 *  - scissor and blend constants go to the runtime's setters, which mark
 *    a value dirty only when it changed;
 *  - set 0 is bound when the set or one of its offsets differs from the
 *    bound one (such a bind marks nothing dirty);
 *  - set 1 is pushed with the bindings of the group's tex_mask whose view,
 *    or sampler where the binding has one, differs from what the run last
 *    pushed there, or that the run has not pushed yet; the other bindings
 *    carry over from that push, as in an ordinary push of fewer bindings.
 *    What set 1 held before the call is not known here, so the run's first
 *    push writes all of its group's bindings.
 *
 * So a run records, byte for byte, what an application makes with the
 * ordinary calls when it skips the redundant ones as above, and saves the
 * calls themselves, their handle lookups and the application's own
 * bookkeeping of what is bound.
 */
VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdDrawRunARMSX2)(VkCommandBuffer commandBuffer, const struct mali_draw_run *run)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   if (!run || run->size != sizeof(*run) || run->abi != MALI_DRAW_RUN_ABI) {
      vk_logw(VK_LOG_OBJS(cmd), "malisx2: vkCmdDrawRunARMSX2: a run of another size or abi");
      return;
   }
   if (!run->group_count)
      return;

   VK_FROM_HANDLE(vk_pipeline_layout, layout, run->layout);
   VK_FROM_HANDLE(mali_descriptor_set, set0, run->set0);
   if (layout->set_count < 2 || !layout->set_layouts[0] || !layout->set_layouts[1]) {
      vk_logw(VK_LOG_OBJS(cmd), "malisx2: vkCmdDrawRunARMSX2: the layout lacks set 0 or set 1");
      return;
   }
   const struct mali_descriptor_set_layout *sl0 =
      mali_descriptor_set_layout(layout->set_layouts[0]);
   const struct mali_descriptor_set_layout *sl1 =
      mali_descriptor_set_layout(layout->set_layouts[1]);
   /* What a bind of set 0 reads its dynamic buffer count from
    * (bound_set_layout). */
   const uint32_t dyn_count = set0 ? set0->layout->dyn_buf_count : sl0->dyn_buf_count;
   const uint32_t bindings = sl1->binding_count < 32 ? BITFIELD_MASK(sl1->binding_count) : ~0u;
   /* Bindings whose sampler is part of what a push writes. */
   uint32_t sampled = 0;
   for (uint32_t b = 0; b < MIN2(sl1->binding_count, 32); b++) {
      if (sl1->bindings[b].type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
         sampled |= BITFIELD_BIT(b);
   }

   struct mali_desc_state *st = &cmd->gfx.desc;
   struct mali_gfx_draw_state *d = &cmd->gfx.draw;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct mali_graphics_pipeline *bound = NULL;
   struct mali_draw_run_cache run_cache;
   run_cache.fau_count = 0;
   d->run = &run_cache;
   /* What this run last pushed to each binding of set 1. */
   VkImageView views[32];
   VkSampler samplers[32];
   uint32_t pushed = 0;

   for (uint32_t i = 0; i < run->group_count; i++) {
      const struct mali_draw_run_group *g = &run->groups[i];
      const struct mali_draw_run_state *s = &run->states[g->state];

      VK_FROM_HANDLE(vk_pipeline, pipeline, s->pipeline);
      struct mali_graphics_pipeline *p = mali_graphics_pipeline(pipeline);
      if (p != bound) {
         MALI_PER_ARCH(cmd_bind_graphics)(cmd, p);
         bound = p;
      }

      /* vkCmdSetScissor and vkCmdSetBlendConstants as the runtime has
       * them: the value, and its set and dirty bits when it changed. */
      if (!BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_VP_SCISSORS) ||
          memcmp(&dyn->vp.scissors[0], &g->scissor, sizeof(g->scissor))) {
         dyn->vp.scissors[0] = g->scissor;
         BITSET_SET(dyn->set, MESA_VK_DYNAMIC_VP_SCISSORS);
         BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_SCISSORS);
      }
      const float bc[4] = {g->blend_constant, g->blend_constant, g->blend_constant,
                           g->blend_constant};
      if (!BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS) ||
          memcmp(dyn->cb.blend_constants, bc, sizeof(bc))) {
         memcpy(dyn->cb.blend_constants, bc, sizeof(bc));
         BITSET_SET(dyn->set, MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS);
         BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS);
      }

      /* Set 0: a bind of another set goes through vkCmdBindDescriptorSets;
       * new offsets of the bound one are what that bind does with them
       * (gfx_note_bind, then the offsets stored). */
      if (!set0 || st->sets[0] != set0) {
         MALI_PER_ARCH(CmdBindDescriptorSets)(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                              run->layout, 0, 1, &run->set0, 2, g->dyn_offset);
      } else {
         uint32_t changed = 0;
         for (uint32_t k = 0; k < dyn_count; k++) {
            const uint32_t off = k < 2 ? g->dyn_offset[k] : 0;
            if (st->dyn_offsets[0][k] != off) {
               changed |= BITFIELD_BIT(k);
               st->dyn_offsets[0][k] = off;
            }
         }
         if (changed) {
            for (unsigned s = 0; s < 2; s++) {
               d->dynoff_srt[s][0] |= changed;
               d->dynoff_fau[s][0] |= changed;
            }
            d->dynoff_pending = MALI_GFX_DYNOFF_VS_SRT | MALI_GFX_DYNOFF_FS_SRT |
                                MALI_GFX_DYNOFF_VS_FAU | MALI_GFX_DYNOFF_FS_FAU;
         }
      }

      /* The group's textures are in binding order, one for each bit of
       * tex_mask. */
      const struct mali_draw_run_texture *tex = &run->textures[g->tex_first];
      uint32_t write = 0;
      unsigned k = 0;
      u_foreach_bit(b, s->tex_mask) {
         const uint32_t bit = BITFIELD_BIT(b);
         if ((bindings & bit) &&
             (!(pushed & bit) || views[b] != tex[k].view ||
              ((sampled & bit) && samplers[b] != tex[k].sampler))) {
            write |= bit;
            views[b] = tex[k].view;
            samplers[b] = tex[k].sampler;
         }
         k++;
      }
      if (write) {
         VkDescriptorImageInfo info[32];
         VkWriteDescriptorSet w[32];
         unsigned n = 0;
         u_foreach_bit(b, write) {
            info[n] = (VkDescriptorImageInfo){
               .sampler = samplers[b],
               .imageView = views[b],
               .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            };
            w[n] = (VkWriteDescriptorSet){
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstBinding = b,
               .descriptorCount = 1,
               .descriptorType = sl1->bindings[b].type,
               .pImageInfo = &info[n],
            };
            n++;
         }
         d->vs_sets_dirty |= BITFIELD_BIT(1);
         d->fs_sets_dirty |= BITFIELD_BIT(1);
         struct push_target t;
         if (!push_begin(cmd, st, MALI_PUSH_SHADOW_GFX, sl1, 1, &t))
            break;
         MALI_PER_ARCH(descriptor_set_write)(t.set, n, w);
         push_end(&t);
         pushed |= write;
      }

      MALI_PER_ARCH(CmdDrawIndexed)(commandBuffer, g->index_count, 1, g->first_index,
                                    g->vertex_offset, 0);
   }
   d->run = NULL;
}
#endif
