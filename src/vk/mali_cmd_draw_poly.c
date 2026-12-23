/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * Indirect draws with a geometry shader or tessellation, and draws with
 * both (mali_cmd_draw.c has the direct draws of each): the counts are read
 * on the GPU by a setup kernel (vk/cl/mali_poly_indirect.h). A file of its
 * own, so that the plain draws' code in mali_cmd_draw.c is compiled as it
 * was.
 */

#include "mali_cmd_state.h"

#include "vk_log.h"

#include "mali_arch.h"
#include "mali_queue.h"

#if PAN_ARCH < 10
#error "mali_cmd_draw_poly.c is written for the command-stream archs (v10, v11, v12)"
#endif

#if MALI_WITH_POLY
#include "poly/tessellator.h"
#include "cl/mali_poly_indirect.h"
#include "mali_pipeline.h"

/* As in mali_cmd_draw.c. */
#define POLY_HEAP_SIZE (64u * 1024 * 1024)
#define POLY_HEAP_HEADER 64

static enum mesa_prim
draw_topology(const struct mali_cmd_buffer *cmd)
{
   const struct mali_graphics_pipeline *p = cmd->gfx.draw.pipeline;
   const VkPrimitiveTopology t = BITSET_TEST(p->dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY)
                                    ? cmd->vk.dynamic_graphics_state.ia.primitive_topology
                                    : p->state.ia.primitive_topology;
   return vk_topology_to_mesa(t);
}

static uint64_t
upload(struct mali_cmd_buffer *cmd, const void *data, size_t size)
{
   struct mali_ptr p = mali_cmd_alloc(cmd, size, 64);
   if (!p.cpu)
      return 0;
   memcpy(p.cpu, data, size);
   return p.gpu;
}

/* ---------------------------------------------------------------------- */
/* Indirect draws with a geometry shader or tessellation                   */

static_assert(MALI_POLY_ATTRIB_STRIDE == MALI_DESCRIPTOR_SIZE, "attribute descriptor size");
static_assert(sizeof(struct mali_poly_indirect) == 344, "struct mali_poly_indirect layout");

/*
 * What an indirect draw with a geometry shader or tessellation needs from
 * the counts in the application's buffer is written by a setup kernel on
 * the vertex/tiler stream (vk/cl/mali_poly_indirect.h), one command at a
 * time: the CPU records the jobs of a direct draw for every command up to
 * the draw count (or the count buffer's maximum), with their workgroup
 * counts and the rasterization draw's command read from what the kernel
 * wrote. A command past the count buffer's count gets counts of 0 and runs
 * nothing. The setup kernel takes the shaders' buffers from libpoly's heap,
 * as the tessellator's own kernels do.
 */

/* mali_gfx_shader_vs_srt with the driver set's address, for the setup
 * kernel. Its own copy: a call with a non-NULL drv in this file costs the
 * plain draws' table build its specialised copy (constant propagation of
 * drv = NULL). */
static uint64_t
poly_vs_srt(struct mali_cmd_buffer *cmd, const struct mali_shader *vs, uint64_t *drv)
{
   const struct vk_vertex_input_state *vi = cmd->gfx.draw.vi;
   uint32_t vb_offset, vb_count;
   const uint32_t count = mali_gfx_vs_drv_count(vs, vi, &vb_offset, &vb_count);
   struct mali_ptr p = mali_cmd_alloc(cmd, count * MALI_DESCRIPTOR_SIZE, MALI_DESCRIPTOR_SIZE);
   if (!p.cpu)
      return 0;
   mali_gfx_pack_vs_drv(cmd, vs, vi, p.cpu, vb_offset, vb_count);
   *drv = p.gpu;
   return mali_gfx_res_table(cmd, vs, &cmd->gfx.desc, p.gpu, count);
}

/* The setup kernel's block for the draw at `draw`, with what the CPU knows:
 * the command, the count, the heap, the index buffer, the first-vertex word
 * of the two compute shaders' FAU blocks (fau 0 for none) and the
 * per-instance attribute offsets in the driver set at `drv`. */
static void
poly_indirect_fill(struct mali_cmd_buffer *cmd, struct mali_poly_indirect *a, bool indexed,
                   uint64_t draw, uint64_t count_va, uint32_t index, uint32_t max_draws,
                   uint64_t heap, uint64_t vs_outputs, const struct mali_shader *const sh[2],
                   const uint64_t fau[2], uint64_t drv)
{
   const struct mali_gfx_draw_state *d = &cmd->gfx.draw;
   memset(a, 0, sizeof(*a));
   a->draw = draw;
   a->count = count_va;
   a->draw_index = index;
   a->max_draws = max_draws;
   a->heap = heap;
   a->sink = PAN_SHADER_OOB_ADDRESS;
   a->vs_outputs = vs_outputs;
   a->vp = d->sysvals.poly.vertex_params;
   if (indexed) {
      a->index_buffer = d->ib.addr;
      a->index_size_B = d->ib.index_size;
      a->index_buffer_range_el = d->ib.size / d->ib.index_size;
   }
   for (unsigned i = 0; i < 2; i++) {
      const int off = sh[i] && fau[i] ? vs_draw_sysval_offset(sh[i]) : -1;
      if (off >= 0)
         a->sysvals[i] = (fau[i] & BITFIELD64_MASK(56)) + off;
   }
   if (drv) {
      a->attribs = drv + MALI_POLY_ATTRIB_OFFSET_WORD;
      a->attrib_mask = instance_attribs(d);
      u_foreach_bit(i, a->attrib_mask) {
         a->attrib_offset[i] = d->vi->attributes[i].offset;
         a->attrib_stride[i] = d->vi_strides[d->vi->attributes[i].binding];
      }
   }
}

/* The setup kernel, then a wait until its writes are seen by the read-only
 * caches the compute jobs read their FAU blocks and attribute descriptors
 * through (which may hold them from an earlier run of this command
 * buffer). gpu: the kernel's block. */
static bool
poly_indirect_setup(struct mali_cmd_buffer *cmd, unsigned kernel, uint64_t gpu)
{
   const struct mali_shader *setup = MALI_PER_ARCH(cmd_meta_shader)(cmd, kernel);
   if (!setup)
      return false;
   const struct mali_meta_tess_push push = {.params = gpu};
   const uint32_t one[3] = {1, 1, 1};
   MALI_PER_ARCH(cmd_vt_dispatch_shader)(cmd, setup, &push, sizeof(push), one);
   if (vk_command_buffer_has_error(&cmd->vk))
      return false;
   struct cs_builder *b = mali_cmd_cs(cmd, MALI_SUBQUEUE_VERTEX_TILER);
   struct cs_index flush_id = mali_cs_scratch_reg32(b, 9);
   cs_move32_to(b, flush_id, 0);
   cs_flush_caches(b, MALI_CS_FLUSH_MODE_NONE, MALI_CS_FLUSH_MODE_NONE,
                   MALI_CS_OTHER_FLUSH_MODE_INVALIDATE, flush_id,
                   cs_defer(0, MALI_SB_IMM_FLUSH));
   cs_wait_slots(b, MALI_SB_MASK(MALI_SB_IMM_FLUSH));
   return true;
}

/* The primitives the tessellator emits for the evaluation shader t. */
static enum mesa_prim
tess_out_prim(const struct mali_tess_shaders *t)
{
   return t->points                            ? MESA_PRIM_POINTS
          : t->mode == TESS_PRIMITIVE_ISOLINES ? MESA_PRIM_LINES
                                               : MESA_PRIM_TRIANGLES;
}

/* With tess_input, the geometry shader's input is the tessellator's output
 * (tessellation with a geometry shader): `draw` is the tessellator's draw
 * (poly_tess_params::out_draws), whose index count is the vertex count of
 * the evaluation shader, which runs as the geometry shader's compute vertex
 * shader and fetches its tessellator index itself. */
static void
draw_gs_indirect(struct mali_cmd_buffer *cmd, bool indexed, uint64_t draw, uint64_t count_va,
                 uint32_t index, uint32_t max_draws, bool tess_input)
{
   struct mali_gfx_draw_state *d = &cmd->gfx.draw;
   const struct mali_gs_shaders *g = d->pipeline->gs;
   const struct poly_gs_info *info = &g->info;
   const enum mesa_prim prim = tess_input ? tess_out_prim(d->pipeline->tess) : draw_topology(cmd);
   const uint64_t heap = MALI_PER_ARCH(cmd_poly_heap)(cmd);
   struct mali_ptr ap = mali_cmd_alloc(cmd, sizeof(struct mali_poly_indirect), 64);
   if (!heap || !ap.cpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   /* The parameter blocks with what does not depend on the counts. */
   const uint32_t wg[3] = {64, 1, 1};
   struct poly_vertex_params vp;
   poly_vertex_params_init(&vp, g->vs_outputs, wg);
   if (indexed)
      vp.index_size_B = d->ib.index_size;
   struct poly_geometry_params gp;
   poly_geometry_params_init(&gp, prim, wg);
   gp.count_buffer_stride = info->count_words * 4;
   if (gp.count_buffer_stride) {
      struct mali_ptr c = mali_cmd_alloc(cmd, 16, 16);
      if (!c.cpu)
         return;
      memset(c.cpu, 0, 16);
      gp.count_buffer = c.gpu;
   }
   for (unsigned i = 0; i < POLY_MAX_SO_BUFFERS; i++)
      gp.xfb_offs_ptrs[i] = gp.xfb_base_original[i] = PAN_SHADER_OOB_ADDRESS;
   for (unsigned i = 0; i < POLY_MAX_VERTEX_STREAMS; i++)
      gp.xfb_prims_generated_counter[i] = gp.prims_generated_counter[i] =
         gp.xfb_overflow[i] = PAN_SHADER_OOB_ADDRESS;
   gp.xfb_any_overflow = PAN_SHADER_OOB_ADDRESS;
   d->sysvals.poly.vertex_params = upload(cmd, &vp, sizeof(vp));
   d->sysvals.poly.geometry_params = upload(cmd, &gp, sizeof(gp));
   if (!d->sysvals.poly.vertex_params || !d->sysvals.poly.geometry_params)
      return;

   /* The compute shaders' blocks as for first vertex and first instance
    * 0; the kernel stores the command's. */
   d->first_vertex = 0;
   d->base_instance = 0;
   uint64_t vs_fau = 0, vs_srt = 0, gs_fau = 0, gs_srt = 0, drv = 0, vs_fau_sv = 0;
   if (!g->fused_slots) {
      struct mali_graphics_sysvals sv;
      mali_gfx_fill_sysvals(cmd, &sv);
      vs_fau = MALI_PER_ARCH(cmd_gfx_fau)(cmd, g->sw_vs, &sv, cmd->push_constants,
                                          sizeof(cmd->push_constants));
      vs_fau_sv = vs_fau;
      vs_srt = poly_vs_srt(cmd, g->sw_vs, &drv);
      if (tess_input) {
         /* The evaluation shader reads no attributes; its first vertex is
          * the tessellator's, 0. */
         drv = 0;
         vs_fau_sv = 0;
      }
      gs_fau = MALI_PER_ARCH(cmd_gfx_fau)(cmd, g->main, &sv, cmd->push_constants,
                                          sizeof(cmd->push_constants));
      gs_srt = mali_gfx_shader_vs_srt(cmd, g->main, NULL);
      if (!vs_srt || !gs_srt || (g->sw_vs->fau.total_count && !vs_fau) ||
          (g->main->fau.total_count && !gs_fau)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
   }

   struct mali_poly_indirect a;
   const struct mali_shader *const sh[2] = {g->sw_vs, g->main};
   const uint64_t fau[2] = {vs_fau_sv, tess_input ? 0 : gs_fau};
   /* The fused shader runs the vertex shader itself (no output buffer). */
   poly_indirect_fill(cmd, &a, indexed, draw, count_va, index, max_draws, heap,
                      g->fused_slots ? 0 : g->vs_outputs, sh, fau, drv);
   a.params = d->sysvals.poly.geometry_params;
   a.prim = prim;
   a.shape = info->shape;
   a.max_indices = info->max_indices;
   a.fused_slots = g->fused_slots;
   memcpy(ap.cpu, &a, sizeof(a));
   if (!poly_indirect_setup(cmd, MALI_META_GS_SETUP_INDIRECT, ap.gpu))
      return;

   if (!g->fused_slots) {
      MALI_PER_ARCH(cmd_vt_dispatch_indirect)(
         cmd, g->sw_vs, vs_srt, vs_fau,
         ap.gpu + offsetof(struct mali_poly_indirect, grid[MALI_POLY_GRID_VS]));
      MALI_PER_ARCH(cmd_vt_dispatch_indirect)(
         cmd, g->main, gs_srt, gs_fau,
         ap.gpu + offsetof(struct mali_poly_indirect, grid[MALI_POLY_GRID_STAGE]));
   }

   /* The draw of what it emitted, by the rasterization shader. */
   const __typeof__(d->ib) saved_ib = d->ib;
   const bool rast_indexed = !g->fused_slots && poly_gs_indexed(info->shape);
   if (rast_indexed) {
      if (info->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
         d->ib.addr = heap + POLY_HEAP_HEADER;
         d->ib.size = POLY_HEAP_SIZE;
         d->ib.index_size = 4;
      } else {
         d->ib.addr = upload(cmd, info->topology, info->max_indices);
         d->ib.size = info->max_indices;
         d->ib.index_size = 1;
         if (!d->ib.addr) {
            d->ib = saved_ib;
            return;
         }
      }
   }
   d->dirty |= MALI_GFX_DIRTY_INDEX | MALI_GFX_DIRTY_VS_FAU | MALI_GFX_DIRTY_VS_SRT;
   MALI_PER_ARCH(cmd_draw_indirect_one)(cmd, rast_indexed,
                                        ap.gpu + offsetof(struct mali_poly_indirect, draw_out));
   d->ib = saved_ib;
   d->dirty |= MALI_GFX_DIRTY_INDEX;
}

/* With then_gs (tessellation with a geometry shader), the tessellator's
 * output goes to the geometry shader (draw_gs_indirect) instead of a draw
 * of the evaluation shader. */
static void
draw_tess_indirect(struct mali_cmd_buffer *cmd, bool indexed, uint64_t draw, uint64_t count_va,
                   uint32_t index, uint32_t max_draws, bool then_gs)
{
   struct mali_gfx_draw_state *d = &cmd->gfx.draw;
   const struct mali_graphics_pipeline *p = d->pipeline;
   const struct mali_tess_shaders *t = p->tess;
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const uint32_t patch_size =
      BITSET_TEST(p->dynamic, MESA_VK_DYNAMIC_TS_PATCH_CONTROL_POINTS)
         ? dyn->ts.patch_control_points
         : p->state.ts.patch_control_points;
   const unsigned domain = t->mode == TESS_PRIMITIVE_ISOLINES ? 0
                           : t->mode == TESS_PRIMITIVE_QUADS  ? 2
                                                              : 1;
   const uint64_t heap = MALI_PER_ARCH(cmd_poly_heap)(cmd);
   struct mali_ptr ap = mali_cmd_alloc(cmd, sizeof(struct mali_poly_indirect), 64);
   const struct mali_shader *count =
      MALI_PER_ARCH(cmd_meta_shader)(cmd, MALI_META_TESS_COUNT_ISOLINES + domain);
   const struct mali_shader *finish = MALI_PER_ARCH(cmd_meta_shader)(cmd, MALI_META_TESS_FINISH);
   const struct mali_shader *write =
      MALI_PER_ARCH(cmd_meta_shader)(cmd, MALI_META_TESS_WRITE_ISOLINES + domain);
   if (!heap || !ap.cpu || !count || !finish || !write) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   const uint64_t out_draws = ap.gpu + offsetof(struct mali_poly_indirect, draw_out);

   /* The parameter blocks with what does not depend on the counts; the
    * setup kernel takes the control shader's outputs, the per-patch
    * counts and the vertex shader's outputs from the heap. */
   const VkTessellationDomainOrigin origin =
      BITSET_TEST(p->dynamic, MESA_VK_DYNAMIC_TS_DOMAIN_ORIGIN) ? dyn->ts.domain_origin
                                                                : p->state.ts.domain_origin;
   struct poly_tess_params tp = {
      .heap = heap,
      .patch_coord_buffer = heap + POLY_HEAP_HEADER,
      .out_draws = out_draws,
      .tcs_per_vertex_outputs = t->tcs_per_vertex_outputs,
      .input_patch_size = patch_size,
      .output_patch_size = t->tcs_output_patch_size,
      .tcs_patch_constants = t->tcs_patch_outputs,
      .tcs_stride_el = t->tcs_output_stride / 4,
      .partitioning = t->spacing == TESS_SPACING_EQUAL ? POLY_TESS_PARTITIONING_INTEGER
                      : t->spacing == TESS_SPACING_FRACTIONAL_ODD
                         ? POLY_TESS_PARTITIONING_FRACTIONAL_ODD
                         : POLY_TESS_PARTITIONING_FRACTIONAL_EVEN,
      .points_mode = t->points,
      .isolines = t->mode == TESS_PRIMITIVE_ISOLINES,
   };
   if (!t->points && t->mode != TESS_PRIMITIVE_ISOLINES)
      tp.ccw = t->ccw ^ (origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT);
   const uint32_t wg[3] = {64, 1, 1};
   struct poly_vertex_params vp;
   poly_vertex_params_init(&vp, t->vs_outputs, wg);
   if (indexed)
      vp.index_size_B = d->ib.index_size;
   d->sysvals.poly.vertex_params = upload(cmd, &vp, sizeof(vp));
   d->sysvals.poly.tess_params = upload(cmd, &tp, sizeof(tp));
   if (!d->sysvals.poly.vertex_params || !d->sysvals.poly.tess_params)
      return;

   /* The vertex and control shaders' blocks as for first vertex and first
    * instance 0. The attributes are read by the vertex shader's job, or
    * by the control shader when it runs the vertex shader itself. */
   d->first_vertex = 0;
   d->base_instance = 0;
   struct mali_graphics_sysvals sv;
   mali_gfx_fill_sysvals(cmd, &sv);
   uint64_t vs_fau = 0, vs_srt = 0, drv = 0;
   if (t->sw_vs) {
      vs_fau = MALI_PER_ARCH(cmd_gfx_fau)(cmd, t->sw_vs, &sv, cmd->push_constants,
                                          sizeof(cmd->push_constants));
      vs_srt = poly_vs_srt(cmd, t->sw_vs, &drv);
   }
   const uint64_t tcs_fau = MALI_PER_ARCH(cmd_gfx_fau)(cmd, t->tcs, &sv, cmd->push_constants,
                                                        sizeof(cmd->push_constants));
   uint64_t tcs_drv = 0;
   const uint64_t tcs_srt = poly_vs_srt(cmd, t->tcs, &tcs_drv);
   if (!t->sw_vs)
      drv = tcs_drv;
   if ((t->sw_vs && !vs_srt) || !tcs_srt || (t->sw_vs && t->sw_vs->fau.total_count && !vs_fau) ||
       (t->tcs->fau.total_count && !tcs_fau)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   struct mali_poly_indirect a;
   const struct mali_shader *const sh[2] = {t->sw_vs, t->tcs};
   const uint64_t fau[2] = {vs_fau, tcs_fau};
   poly_indirect_fill(cmd, &a, indexed, draw, count_va, index, max_draws, heap, t->vs_outputs,
                      sh, fau, drv);
   a.params = d->sysvals.poly.tess_params;
   a.prim = patch_size;
   a.tcs_stride = t->tcs_output_stride;
   memcpy(ap.cpu, &a, sizeof(a));
   if (!poly_indirect_setup(cmd, MALI_META_TESS_SETUP_INDIRECT, ap.gpu))
      return;

   if (t->sw_vs)
      MALI_PER_ARCH(cmd_vt_dispatch_indirect)(
         cmd, t->sw_vs, vs_srt, vs_fau,
         ap.gpu + offsetof(struct mali_poly_indirect, grid[MALI_POLY_GRID_VS]));
   MALI_PER_ARCH(cmd_vt_dispatch_indirect)(
      cmd, t->tcs, tcs_srt, tcs_fau,
      ap.gpu + offsetof(struct mali_poly_indirect, grid[MALI_POLY_GRID_STAGE]));

   /* The tessellator: count, then (always: it writes the draw, of nothing
    * for a draw without patches) the offsets, then the indices. */
   const struct mali_meta_tess_push push = {.params = d->sysvals.poly.tess_params};
   const uint32_t one[3] = {1, 1, 1};
   MALI_PER_ARCH(cmd_vt_dispatch_shader_indirect)(
      cmd, count, &push, sizeof(push),
      ap.gpu + offsetof(struct mali_poly_indirect, grid[MALI_POLY_GRID_COUNT]));
   MALI_PER_ARCH(cmd_vt_dispatch_shader)(cmd, finish, &push, sizeof(push), one);
   MALI_PER_ARCH(cmd_vt_dispatch_shader_indirect)(
      cmd, write, &push, sizeof(push),
      ap.gpu + offsetof(struct mali_poly_indirect, grid[MALI_POLY_GRID_WRITE]));

   if (then_gs) {
      draw_gs_indirect(cmd, false, out_draws, 0, 0, 1, true);
      return;
   }

   /* The draw of the tessellator's indices, into the heap. */
   const __typeof__(d->ib) saved_ib = d->ib;
   d->ib.addr = heap + POLY_HEAP_HEADER;
   d->ib.size = POLY_HEAP_SIZE;
   d->ib.index_size = 4;
   d->dirty |= MALI_GFX_DIRTY_INDEX | MALI_GFX_DIRTY_VS_FAU | MALI_GFX_DIRTY_VS_SRT;
   MALI_PER_ARCH(cmd_draw_indirect_one)(cmd, true, out_draws);
   d->ib = saved_ib;
   d->dirty |= MALI_GFX_DIRTY_INDEX;
}

/* A direct draw with tessellation and a geometry shader: the indirect form
 * of its command, which it writes here. */
void
MALI_PER_ARCH(cmd_draw_tess_gs)(struct mali_cmd_buffer *cmd, const struct mali_draw_info *di)
{
   struct mali_ptr c = mali_cmd_alloc(cmd, sizeof(VkDrawIndexedIndirectCommand), 4);
   if (!c.cpu)
      return;
   uint32_t *w = c.cpu;
   w[0] = di->count;
   w[1] = di->instance_count;
   if (di->indexed) {
      w[2] = di->first_index;
      w[3] = (uint32_t)di->vertex_offset;
      w[4] = di->first_instance;
   } else {
      w[2] = (uint32_t)di->vertex_offset;
      w[3] = di->first_instance;
   }
   draw_tess_indirect(cmd, di->indexed, c.gpu, 0, 0, 1, true);
}

void
MALI_PER_ARCH(cmd_draw_poly_indirect)(struct mali_cmd_buffer *cmd, bool indexed, uint64_t params,
                                      uint32_t stride, uint64_t count_va, uint32_t max_draws)
{
   struct mali_gfx_draw_state *d = &cmd->gfx.draw;
   for (uint32_t i = 0; i < max_draws && !vk_command_buffer_has_error(&cmd->vk); i++) {
      const uint64_t draw = params + (uint64_t)i * stride;
      if (d->pipeline->gs && !d->pipeline->tess)
         draw_gs_indirect(cmd, indexed, draw, count_va, i, max_draws, false);
      else
         draw_tess_indirect(cmd, indexed, draw, count_va, i, max_draws, d->pipeline->gs != NULL);
   }
}
#endif /* MALI_WITH_POLY */
