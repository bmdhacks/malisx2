/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * Render passes and draws: what the command buffer keeps about the
 * current render pass and the graphics state, and the internal interfaces
 * between mali_fb.c (pass layout, framebuffer descriptors, frame shaders),
 * mali_cmd_state.[ch] (binds, the per-draw descriptor builders and dirty
 * bits), mali_cmd_render.c (tiler descriptors, fragment jobs),
 * mali_cmd_draw.c (draws, full-screen draws) and mali_cmd_meta_gfx.c
 * (internal fragment shaders for preloads, clears and blits). mali_fb.c,
 * mali_cmd_state.[ch] and mali_cmd_meta_gfx.c are shared with the
 * job-manager back half and built per arch, as are the back halves'
 * functions declared here (mali_cmd_render.c and mali_cmd_draw.c on v11,
 * the mali_jm_* files on v7 and v9): every function below has a mali_v7_,
 * a mali_v9_ and a mali_v11_ variant (MALI_PER_ARCH), except where an #if
 * limits one to some arches (cmd_run_fullscreen: v7 has no Fullscreen
 * job).
 */

#ifndef MALI_CMD_GFX_H
#define MALI_CMD_GFX_H

#include <stdbool.h>
#include <stdint.h>

#include "util/format/u_formats.h"
#include "vulkan/vulkan_core.h"
#include "vk_alloc.h"

#include "kbase/kbase.h"
#include "util/list.h"

#include "mali_arch.h"
#include "mali_cover.h"
#include "mali_descriptor_set.h"
#include "mali_pipeline.h"

struct mali_cmd_buffer;
struct mali_device;
struct nir_shader;
struct mali_graphics_pipeline;
struct mali_image;
struct mali_shader;

/* ---------------------------------------------------------------------- */
/* Command-buffer memory (both back halves)                                */

/* Command-buffer memory comes in 64 KiB slabs recycled through the device;
 * anything larger gets its own allocation, freed at reset, except on v7,
 * where blocks up to 1 MiB come from 1 MiB slabs that are recycled too
 * (mali_jm_cmd_buffer.c). */
#define MALI_CMD_SLAB_SIZE (64 * 1024)

struct mali_cmd_slab {
   struct list_head link;
   struct mali_kbase_bo bo;
   /* Kept on the device's free list for reuse: a standard slab, or on v7
    * a 1 MiB slab (else a dedicated BO). */
   bool recycle;
   /* A MALI_WLS_SLAB_SIZE slab, kept on the device's free_wls_slabs. */
   bool wls;
};

#define MALI_WLS_SLAB_SIZE (4ull << 20)
#define MALI_FREE_WLS_SLABS_MAX 16

/* The slab a command buffer carves its dispatches' WLS buffers from. */
struct mali_wls_state {
   uint64_t gpu, size, used;
};

struct mali_ptr {
   void *cpu;
   uint64_t gpu;
};

/* The slow path of mali_cmd_alloc (the back half's command buffer
 * header): a new slab, or a dedicated allocation for a large block (on v7
 * a block up to 1 MiB comes from the current 1 MiB slab). */
MALI_PER_ARCH_DECL(struct mali_ptr, cmd_alloc_slow,
                   (struct mali_cmd_buffer *cmd, uint64_t size, uint64_t align));

/*
 * Descriptor sets bound at one bind point, with their dynamic offsets.
 *
 * push[i] is the backing storage of a push descriptor set
 * (VK_KHR_push_descriptor) at set index i: sets[i] points here while a
 * push, not a real bound set, is the most recent thing at that index
 * (mali_cmd_state.c, cmd_push_descriptor_set). The command buffer's reset
 * zeroes this struct, which clears push[i].layout and so stops a later
 * push mistaking leftover bytes in reused command-buffer memory for an
 * earlier push's contents.
 */
struct mali_desc_state {
   struct mali_descriptor_set *sets[MALI_MAX_SETS];
   uint32_t dyn_offsets[MALI_MAX_SETS][MALI_MAX_DYNAMIC_BUFFERS];
   struct mali_descriptor_set push[MALI_MAX_SETS];
};

/*
 * The CPU-side copy of a push descriptor set's slots, in cached host
 * memory. Command memory is CPU-uncached, and reading it back is slow
 * (about 0.7 us for ARMSX2's texture set on the G57, once per draw), so a
 * push that keeps bindings from the previous push reads them from here
 * instead of from the previous push's block. A push writes its
 * descriptors into the copy and then copies the whole set into its new
 * block of command memory (mali_cmd_state.c, push_begin and push_end).
 *
 * One per bind point and set index, owned by the command buffer and kept
 * across resets (the contents count only while push[idx] says the push is
 * still current; a reset clears that). The command buffer's destroy frees
 * them (mali_push_shadows_fini).
 */
struct mali_push_shadow {
   void *data;
   uint32_t size;            /* bytes allocated */
};

enum {
   MALI_PUSH_SHADOW_GFX = 0,
   MALI_PUSH_SHADOW_COMPUTE = 1,
};

struct mali_push_shadows {
   struct mali_push_shadow s[2][MALI_MAX_SETS];
};

static inline void
mali_push_shadows_fini(struct mali_push_shadows *ps, const VkAllocationCallbacks *alloc)
{
   for (unsigned b = 0; b < 2; b++) {
      for (unsigned i = 0; i < MALI_MAX_SETS; i++) {
         vk_free(alloc, ps->s[b][i].data);
         ps->s[b][i].data = NULL;
         ps->s[b][i].size = 0;
      }
   }
}

/* Layers one Tiler Context covers: 8 on v11, 1 on v7 and v9 (Mesa v9,
 * panvk JM and the T820 blob use one per layer). Per-arch code only. */
#if defined(PAN_ARCH) && PAN_ARCH < 10
#define MALI_LAYERS_PER_TILER_CTX 1
#else
#define MALI_LAYERS_PER_TILER_CTX 8
#endif
#define MALI_MAX_RENDER_LAYERS 256
#define MALI_MAX_VBS 16

/* The fixed hierarchy mask the blob runs every ARMSX2-sized pass with
 * (levels 1, 3, 5, 7). */
#define MALI_TILER_HIERARCHY_MASK 0xaa

/* The hardware sample pattern of a pass with `samples` samples (1 or 4;
 * pan_sample_pattern). The rotated 4x grid is Vulkan's standard 4-sample
 * pattern. A macro: the genxml enums are per arch. */
#define MALI_SAMPLE_PATTERN(samples)                                                   \
   ((samples) == 4 ? MALI_SAMPLE_PATTERN_ROTATED_4X_GRID : MALI_SAMPLE_PATTERN_SINGLE_SAMPLED)

enum mali_att_load {
   MALI_ATT_LOAD_DONT_CARE = 0,
   MALI_ATT_LOAD_CLEAR,
   MALI_ATT_LOAD_LOAD,
};

/*
 * One attachment plane as the framebuffer descriptors see it: a plane of
 * an image, one mip level, a range of layers starting at `layer`.
 */
struct mali_fb_target {
   const struct mali_image *image;  /* NULL: no attachment */
   unsigned plane;
   unsigned level;
   unsigned layer;
   enum pipe_format format;         /* colour: view format; Z/S: the plane's */
   enum mali_att_load load;
   bool store;
   /* The store op is NONE (store is false): a pass split for the
    * provoking vertex (mali_fb.c split_provoking) leaves it unstored. */
   bool store_none;
   /* The frame shader writes this target: a load, or a clear that a
    * partly covered tile cannot do through the tile buffer. */
   bool preload;
   /* Every tile of the bounding box is written back: a blit's target, or
    * on v7 an AFBC target of a pass whose tiles are smaller than a
    * superblock (mali_fb.c fb_begin). */
   bool always_write;
};

/*
 * A resolve at the end of a render pass instance: where a multisampled
 * attachment is resolved to (VkRenderingAttachmentInfo's resolve image
 * view and mode). Kept beside the pass, not in it (mali_fb.c), so that a
 * pass without resolves copies and clears no more than before.
 */
struct mali_fb_resolve {
   const struct mali_image *image;
   unsigned plane;
   unsigned level;
   unsigned layer;
   enum pipe_format format;
   VkResolveModeFlagBits mode;
};

#define MALI_FB_RESOLVE_Z 8
#define MALI_FB_RESOLVE_S 9

struct mali_fb_resolves {
   uint32_t mask;                   /* bit i: rt[i]; MALI_FB_RESOLVE_Z, _S */
   struct mali_fb_resolve rt[8], z, s;
};

struct mali_meta_fs_key;
struct mali_meta_fs_push;

/* An internal pass whose colour frame shader is given (blits): it runs on
 * every tile and writes render target 0. */
struct mali_render_blit {
   const struct mali_meta_fs_key *key;
   const struct mali_meta_fs_push *push;
   const uint32_t (*textures)[8];
   unsigned texture_count;
   const uint32_t *sampler;
};

/* What a render pass instance is made of: vkCmdBeginRendering's info, or an
 * internal pass (image clears, blits). */
struct mali_render_desc {
   uint32_t width, height;          /* framebuffer size */
   VkRect2D area;                   /* render area */
   uint32_t layer_count;
   uint32_t rt_count;               /* colour attachments (0..8) */
   struct mali_fb_target rt[8];
   VkClearColorValue clear_color[8];
   struct mali_fb_target z, s;
   float clear_depth;
   uint8_t clear_stencil;
   /* Multiview: the views the pass renders, view i into layer i
    * (maxMultiviewViewCount is 8); 0 without multiview. Only these layers
    * are loaded, cleared, drawn and stored. */
   uint8_t view_mask;
   const struct mali_render_blit *blit;
};

/*
 * Whether a pass's depth preload may be laid out as Arm's driver does it
 * (frame shader slot 0, mode Early ZS Always; mali_fb.c
 * build_frame_shaders). Measured on the Mali-G57 only, where a pass that
 * preloads colour and depth over a 2560x2112 target takes 1.7 ms instead of
 * 3.7 ms. Other arches keep the colour-first, Intersect layout their output
 * was checked with.
 */
#define MALI_PRELOAD_ZS_EARLY (PAN_ARCH == 9)

/* The fewest vertices a pass has to draw for Early ZS Always (summed over its
 * draws, instances and indices counted): a pass with little geometry is made
 * slower by it (it preloads every tile), and most of ARMSX2's passes draw a
 * few hundred to a few thousand vertices in one to four draws. */
#define MALI_PRELOAD_EARLY_MIN_VERTICES 10000

struct mali_render_state {
   bool active;
   /* A draw of the pass copied uniform-buffer words into a FAU block with
    * prebuilt stores the stream builder does not track (emit_ubo_push);
    * flush_tiling waits for them. */
   bool ubo_stores;
   /* A compute job ran on the vertex/tiler stream in this pass
    * (cmd_vt_dispatch). It takes an iterator entry of its own, and the
    * draws after it signal that one, so the draws before it signal another
    * entry than the one the end of the pass waits for (flush_tiling). */
   bool vt_jobs;
   struct mali_render_desc desc;

   /* Tile-buffer layout (pan_select_fb_tile_size). */
   uint32_t rt_count;               /* >= 1: the hardware wants one */
   uint32_t tile_size;              /* pixels per tile */
   uint32_t cbuf_alloc;             /* colour bytes per tile, 1 KiB aligned */
   uint32_t rt_offset[8];           /* tile-buffer offset of each target */

   /* Bounding box of the fragment job, inclusive, and whether the render
    * area leaves tiles partly covered. */
   uint32_t minx, miny, maxx, maxy;
   bool partial_tiles;
   /* Samples per pixel of the pass: its attachments' (1 or 4; mali_fb.c
    * fb_begin), or for a pass without attachments its first draw's
    * (samples_from_draw, mali_fb_draw_samples). */
   uint8_t samples;
   bool samples_from_draw;

   /* The part of the bounding box the pass's draws can reach (their
    * scissor boxes), for the depth preload's frame-shader mode
    * (mali_fb.c). Only kept where MALI_PRELOAD_ZS_EARLY. */
   struct mali_cover cover;

   /* Transaction elimination: the colour target whose CRCs the pass
    * keeps (-1: none) and the low word of its CRC Clear Color without the
    * seed (mali_fb_build). */
   int crc_rt;
   uint32_t crc_clear_lo;

   /* The pass's provoking-vertex mode: the Tiler Context's and
    * Framebuffer Parameters' First provoking vertex bit on v9 and later,
    * one bit for the whole pass; on v7 only the in-pass full-screen Tiler
    * jobs read it, each draw has its own bit. True, the hardware and
    * Vulkan default, until the pass's first app draw sets it from its
    * pipeline (pv_set). On v9 and later pv_need is the mode a draw that
    * reads a flat input fixed (MALI_PV_FIRST, MALI_PV_LAST; 0: none yet):
    * a later such draw in the other mode splits the pass (mali_fb.c
    * mali_fb_provoking). */
   bool first_provoking_vertex;
   bool pv_set;
   uint8_t pv_need;

   /* v10's CRC (mali_fb_build, mali_cmd_render.c): the pass covers every
    * tile of the CRC target, and Framebuffer Parameters word 12 and word 1
    * of the target's Render Target as packed (CRC read and write on). The
    * fields sit in what was padding, so the layout v11 uses is
    * unchanged. */
   bool crc_covers_image;
   uint32_t crc_fbd_flags;

   /* Set by the first draw or full-screen draw of the pass. */
   uint64_t tiler;                  /* Tiler Contexts, 0 if nothing tiled */
   void *tiler_cpu;
   uint32_t td_count;
   uint32_t crc_rt_flags;           /* v10's CRC, see crc_fbd_flags */
   uint64_t tsd;                    /* the pass's Local Storage descriptor */
   void *tsd_cpu;
   uint32_t tls_size;               /* largest per-thread TLS of the pass */
   uint32_t draws;                  /* RUN_IDVS + RUN_FULLSCREEN in the pass */
   /* Vertices (index counts) of the pass's draws, where MALI_PRELOAD_ZS_EARLY. */
   uint64_t verts;
   /* Timing regions of the pass, 0 when not timed. */
   uint32_t measure_vt, measure_frag;
};

/* Graphics state registers the next draw has to (re)write. */
enum mali_gfx_dirty {
   MALI_GFX_DIRTY_PIPELINE = 1u << 0,   /* SPDs, tiler flags, DCD words, sizes */
   MALI_GFX_DIRTY_VS_SRT   = 1u << 1,
   MALI_GFX_DIRTY_FS_SRT   = 1u << 2,
   MALI_GFX_DIRTY_VS_FAU   = 1u << 3,
   MALI_GFX_DIRTY_FS_FAU   = 1u << 4,
   MALI_GFX_DIRTY_BLEND    = 1u << 5,
   MALI_GFX_DIRTY_ZSD      = 1u << 6,
   MALI_GFX_DIRTY_VIEWPORT = 1u << 7,   /* scissor box, depth clamps */
   MALI_GFX_DIRTY_INDEX    = 1u << 8,
   MALI_GFX_DIRTY_PASS     = 1u << 9,   /* TILER_CTX, TSD */
   MALI_GFX_DIRTY_OQ       = 1u << 10,  /* the occlusion query the draws count into */
   MALI_GFX_DIRTY_ALL      = (1u << 11) - 1,
};

/*
 * mali_gfx_bind::slow and mali_gfx_draw_state::slow_mask: a draw whose
 * pipeline has a bit the mask has takes the slow part of
 * mali_gfx_update_dirty, one test for all of them. DYNAMIC: the pipeline
 * repacks its words from dynamic state (always in the mask). ANY: every
 * pipeline; in the mask until the pass's first app draw sets the pass's
 * provoking-vertex mode. FLAT_FIRST, FLAT_LAST: a pipeline whose draws
 * depend on the provoking vertex (v9 and later), in that mode; in the
 * mask while the pass has not fixed that mode (mali_fb_provoking). POLY:
 * a pipeline with a geometry or tessellation stage, whose lowering reads
 * the mode from the command buffer's state (always in the mask).
 */
#define MALI_GFX_SLOW_DYNAMIC    (1u << 0)
#define MALI_GFX_SLOW_ANY        (1u << 1)
#define MALI_GFX_SLOW_FLAT_FIRST (1u << 2)
#define MALI_GFX_SLOW_FLAT_LAST  (1u << 3)
#define MALI_GFX_SLOW_POLY       (1u << 4)
#define MALI_GFX_SLOW_ALWAYS     (MALI_GFX_SLOW_DYNAMIC | MALI_GFX_SLOW_POLY)
#define MALI_GFX_SLOW_PV         (MALI_GFX_SLOW_ANY | MALI_GFX_SLOW_FLAT_FIRST | MALI_GFX_SLOW_FLAT_LAST)

/* mali_gfx_draw_state::dynoff_pending. */
#define MALI_GFX_DYNOFF_VS_SRT (1u << 0)
#define MALI_GFX_DYNOFF_FS_SRT (1u << 1)
#define MALI_GFX_DYNOFF_VS_FAU (1u << 2)
#define MALI_GFX_DYNOFF_FS_FAU (1u << 3)

struct mali_gfx_draw_state {
   struct mali_graphics_pipeline *pipeline;
   uint32_t dirty;
   /* MALI_GFX_SLOW_*: what sends a draw down the slow part of
    * mali_gfx_update_dirty. Set by mali_fb_begin and mali_fb_provoking. */
   uint32_t slow_mask;

   /* The occlusion query active (vkCmdBeginQuery) and not ended yet: the
    * GPU address of its counter, 0 when there is none, and whether it
    * counts samples (VK_QUERY_CONTROL_PRECISE_BIT) or only whether any
    * passed. Draws recorded meanwhile carry them (MALI_GFX_DIRTY_OQ). */
   uint64_t oq_addr;
   bool oq_precise;
   /* (These two sit in what would be padding.) The tessellator's heap was
    * emptied in this command buffer. */
   bool poly_heap_reset;
   /* The viewport this pass of a draw goes to: 0, or for a pipeline whose
    * vertex shader writes gl_ViewportIndex, each viewport in turn
    * (mali_cmd_draw.c). */
   uint32_t vp_pass;

   struct {
      uint64_t addr;
      uint64_t size;
   } vb[MALI_MAX_VBS];

   struct {
      uint64_t addr;
      uint32_t size;
      uint32_t index_size;          /* bytes, 0 when none bound */
   } ib;

   /* The last values the FAU blocks were built with. */
   int32_t first_vertex;
   uint32_t base_instance;
   uint32_t draw_id;                /* v7, v9: DrawIndex */
   uint32_t view_index;             /* v7, v9: the view being drawn (multiview) */
   uint64_t blend_descs[8];         /* fs.blend_descs, from the last blend build */
   uint32_t blend_shader_mask;      /* targets blended by a shader, last blend build */

   /* Vertex input the draws read: the bound pipeline's static state, or
    * the command buffer's dynamic state where the pipeline leaves it
    * dynamic (mali_cmd_bind_graphics). */
   const struct vk_vertex_input_state *vi;
   const uint16_t *vi_strides;

   /* System values kept here as the shaders read them: the last
    * geometry-shader draw's libpoly parameter blocks, which its
    * rasterization shader reads (mali_cmd_draw.c draw_gs). */
   struct mali_gfx_draw_sysvals sysvals;

   /* The mali_gfx_bind table keys of the tables in SRT_0 and SRT_2. */
   uint32_t vs_srt_key, fs_srt_key;
   /* Descriptor sets bound since each stage's table was built. */
   uint32_t vs_sets_dirty, fs_sets_dirty;
   /* v9 and later: dynamic offsets that changed in a bind, one bit per
    * dynamic buffer of each set, since the vertex [0] and fragment [1]
    * stage's table (srt) or FAU block (fau) was built. A rebind of the
    * set already bound with only new offsets leaves vs/fs_sets_dirty
    * alone; the draw rebuilds what reads a changed offset
    * (mali_gfx_dynoff_dirty). dynoff_pending: MALI_GFX_DYNOFF_* bits of
    * the arrays that may hold a bit. */
   uint32_t dynoff_srt[2][MALI_MAX_SETS];
   uint32_t dynoff_fau[2][MALI_MAX_SETS];
   uint32_t dynoff_pending;

   /* What the IDVS staging registers hold (0..63 on v10 and v11, 0..65 on v12 and v13),
    * per 32-bit register, where regs_valid says it is known: a draw writes
    * only the registers whose value changes. Only mali_cmd_draw.c writes
    * these registers; anything else that does clears regs_valid. */
   BITSET_DECLARE(regs_valid, 66);
   uint32_t regs[66];

   /* The pipeline's words repacked with this command buffer's dynamic
    * state, for pipelines whose baked words depend on it. */
   struct mali_gfx_baked dyn_baked;

   /* Inside vkCmdDrawRunARMSX2, what the run built once for its groups
    * (struct mali_draw_run_cache, mali_cmd_state.h); NULL otherwise. Last,
    * so that the fields every draw reads keep their offsets. */
   struct mali_draw_run_cache *run;
};

/* ---------------------------------------------------------------------- */
/* Compute dispatch (CSF: mali_cmd_dispatch.c; JM: mali_jm_cmd_dispatch.c) */

/*
 * One compute dispatch: FAU from push constants and the compute system
 * values, the resource table from the bound sets (desc may be NULL for
 * shaders without descriptors), TLS/WLS; RUN_COMPUTE on the compute
 * subqueue (CSF) or a Compute job in the open batch's vtc chain (JM).
 */
MALI_PER_ARCH_DECL(void, cmd_dispatch_shader,
                   (struct mali_cmd_buffer *cmd, const struct mali_shader *cs,
                    const struct mali_desc_state *desc, const void *push, uint32_t push_size,
                    const uint32_t base[3], const uint32_t groups[3]));

/* A dispatch of an internal shader whose resource table 0 holds a sampler
 * at index 0 and `textures` (packed Texture descriptors) from index 1; on
 * v7, `textures` are the dispatch's Texture table, next to a Sampler table
 * of one nearest sampler. */
MALI_PER_ARCH_DECL(void, cmd_dispatch_meta,
                   (struct mali_cmd_buffer *cmd, const struct mali_shader *cs,
                    const void *push, uint32_t push_size, const uint32_t groups[3],
                    const uint32_t (*textures)[8], unsigned texture_count));

/* Internal shader m (enum mali_meta_shader, mali_cmd_copy.c), compiled on
 * first use; NULL with the command buffer's error set on failure. */
MALI_PER_ARCH_DECL(const struct mali_shader *, cmd_meta_shader,
                   (struct mali_cmd_buffer *cmd, unsigned m));

/* Compiles the tessellator's shaders for a domain (0 isolines, 1
 * triangles, 2 quads) ahead of the first draw. */
MALI_PER_ARCH_DECL(void, meta_tess_warm, (struct mali_device *dev, unsigned domain));

/* The internal copy/fill shaders, blend shaders and internal fragment
 * shaders of a device, freed at device destruction (mali_cmd_copy.c). */
MALI_PER_ARCH_DECL(void, meta_finish, (struct mali_device *dev));

/* ---------------------------------------------------------------------- */
/* mali_cmd_render.c (the back half's render pass; JM: mali_jm_cmd_render.c) */

/* Start a render pass instance. rt/z/s images must be bound. */
MALI_PER_ARCH_DECL(void, cmd_render_begin,
                   (struct mali_cmd_buffer *cmd, const struct mali_render_desc *desc));
/* End it: tiling finished, fragment jobs, heap release. */
MALI_PER_ARCH_DECL(void, cmd_render_end, (struct mali_cmd_buffer *cmd));

/* Before the first tiled job of the pass: tiler contexts, the pass TSD,
 * HEAP_OPERATION{Vertex/Tiler Started}. False on allocation failure (the
 * command buffer has the error). */
MALI_PER_ARCH_DECL(bool, cmd_render_tiler, (struct mali_cmd_buffer *cmd));

/* Repacks every layer's Tiler Context with the pass's current
 * first_provoking_vertex: for when a full-screen draw built them (with
 * the default), or draws whose fragment shader reads no flat input did,
 * before a pipeline set the pass's mode (mali_fb_provoking). A no-op
 * write of the same static words the initial build packed, so it is
 * safe to call again mid-recording. */
MALI_PER_ARCH_DECL(void, cmd_render_tiler_set_provoking_vertex,
                   (struct mali_cmd_buffer *cmd));

/* ---------------------------------------------------------------------- */
/* mali_fb.c: the frontend-neutral part of a render pass                   */

/*
 * The start of a pass: resets gfx.render to desc, picks the tile size and
 * tile-buffer layout, the bounding box, and which targets the frame
 * shaders preload (loads, and border loads of partly covered tiles); marks
 * every draw state group dirty. True when some target is preloaded: the
 * back half then makes earlier attachment writes visible to the texture
 * unit.
 */
MALI_PER_ARCH_DECL(bool, fb_begin,
                   (struct mali_cmd_buffer *cmd, const struct mali_render_desc *desc));

/* mali_render_state::pv_need and mali_gfx_bind::pv_need. */
#define MALI_PV_FIRST 1
#define MALI_PV_LAST  2

/*
 * From the draw (mali_gfx_update_dirty), when its pipeline has a
 * MALI_GFX_SLOW_PV bit in the slow mask: the first app draw of the pass
 * sets the pass's provoking-vertex mode from its pipeline. On v9 and later
 * the mode is one bit for the pass, and only a draw whose fragment shader
 * reads a flat input depends on it; the first such draw fixes it, and one
 * in the other mode ends the pass storing every target and goes on in a
 * new one that loads them, as a suspended and resumed render pass
 * instance does. Updates the slow mask. False on allocation failure.
 */
MALI_PER_ARCH_DECL(bool, fb_provoking, (struct mali_cmd_buffer *cmd));

/* A pass without attachments takes its sample count from its first draw's
 * rasterization samples (Vulkan has every draw of such a pass agree):
 * called by cmd_render_tiler when r->samples_from_draw, before the tiler
 * contexts are packed. */
MALI_PER_ARCH_DECL(void, fb_draw_samples, (struct mali_cmd_buffer *cmd));

/* Whether the pass needs fragment work: it tiled something, or a stored
 * target is cleared or always written. */
MALI_PER_ARCH_DECL(bool, fb_pass_has_work, (const struct mali_render_state *r));

/*
 * The pass's framebuffer descriptors, one per layer, each followed by its
 * ZS/CRC extension (when there is depth, stencil or a CRC target) and its
 * render targets; the frame shaders' Draw descriptors. Chooses the CRC
 * target (r->crc_rt, r->crc_clear_lo: the CRC Clear Color's low word
 * without the seed, which the back half fills in). The tiler pointer of
 * layer l is r->tiler + (l / MALI_LAYERS_PER_TILER_CTX) Tiler Contexts.
 * Returns the first descriptor's address tagged for the fragment job's
 * FBD pointer and *size_out the size of one layer's descriptors; 0 on
 * failure.
 */
MALI_PER_ARCH_DECL(uint64_t, fb_build,
                   (struct mali_cmd_buffer *cmd, struct mali_render_state *r,
                    uint32_t *size_out));

/* Fills the pass's Local Storage descriptor (allocated by
 * mali_fb_alloc_tsd, mali_cmd_state.h): TLS for the largest per-thread
 * need of the pass's shaders, no workgroup memory. */
MALI_PER_ARCH_DECL(void, fb_fill_tsd,
                   (struct mali_cmd_buffer *cmd, struct mali_render_state *r));

/* ---------------------------------------------------------------------- */
/* mali_cmd_state.c                                                        */

/* A TLS buffer of the command buffer's own for at least tls_size bytes per
 * thread, or the larger one it already uses (cmd->tls). 0 on failure. */
MALI_PER_ARCH_DECL(uint64_t, cmd_tls_buffer, (struct mali_cmd_buffer *cmd, uint32_t tls_size));
/* Reset or destroy of a command buffer that owns TLS buffers (the caller
 * tests cmd->tls_bufs and clears cmd->tls): they go back to the device's
 * pool. */
MALI_PER_ARCH_DECL(void, cmd_tls_release, (struct mali_cmd_buffer *cmd));
/* A ONE_TIME_SUBMIT command buffer that owns TLS buffers (the caller
 * tests cmd->tls_bufs) was submitted: its TLS buffers go to
 * the device's retired list until the queue reaches req (n words: the
 * submit's mali_sync req), when they become free again. */
MALI_PER_ARCH_DECL(void, cmd_tls_retire,
                   (struct mali_cmd_buffer *cmd, const uint64_t *req, unsigned n));

/*
 * Transaction elimination (CRC).
 *
 * mali_cmd_crc_invalidate: the image's level 0 was or will be written
 * other than by a render pass that keeps its CRCs (a copy, a barrier from
 * an undefined layout, a pass where it is not the CRC target). Bumps the
 * CRC seed in the image's header from the fragment stream, which is where
 * every pass reads it, so the bump lands between the passes before and
 * after it in recording order. No-op for images without CRC.
 */
MALI_PER_ARCH_DECL(void, cmd_crc_invalidate,
                   (struct mali_cmd_buffer *cmd, const struct mali_image *image));

/* Knobs for the device CRC test; the driver runs with the defaults
 * (mali_image.c, compiled once: one set for every arch). */
struct mali_crc_options {
   bool disable;               /* no CRC at all */
   bool skip_copy_invalidate;  /* tests only: copies leave the CRC valid */
   bool always_preload;        /* colour preload runs on every tile */
   bool empty_tile_read;
   bool empty_tile_write;
};
/* Hidden like everything in the .so, said here so the per-pass code that
 * reads it from another file addresses it directly, not through the GOT. */
extern struct mali_crc_options mali_crc_options __attribute__((visibility("hidden")));

/* A render-target Blend descriptor's words for a colour target (the
 * internal part the fragment shader's BLEND instruction reads;
 * mali_fb.c). */
MALI_PER_ARCH_DECL(void, pack_opaque_blend,
                   (enum pipe_format format, unsigned rt, uint32_t out[4]));

/* vkCmdBindPipeline for a graphics pipeline. */
MALI_PER_ARCH_DECL(void, cmd_bind_graphics,
                   (struct mali_cmd_buffer *cmd, struct mali_graphics_pipeline *p));

/* The FAU block of a graphics-stage shader: its used sysval words, then
 * its used push-constant words, its constants, its pushed uniform-buffer
 * words (zero; the GPU copies them), the dynamic offsets it reads (from
 * cmd->gfx.desc), then promoted constants. `sysvals` is a
 * struct mali_graphics_sysvals. Returns the GPU address with the word
 * count in bits 56+, or 0 on failure / no FAU. */
MALI_PER_ARCH_DECL(uint64_t, cmd_gfx_fau,
                   (struct mali_cmd_buffer *cmd, const struct mali_shader *s,
                    const void *sysvals, const void *push, uint32_t push_size));

/* The same block written at out, whose GPU address is self, for blocks the
 * caller allocates itself (v10/v11 indirect draws: one per draw). */
#if !defined(PAN_ARCH) || PAN_ARCH >= 10
MALI_PER_ARCH_DECL(void, gfx_fau_fill,
                   (const struct mali_shader *s, const void *sysvals, const void *push,
                    uint32_t push_size, const struct mali_desc_state *desc, uint64_t self,
                    void *out));
#endif

/* ---------------------------------------------------------------------- */
/* mali_cmd_draw.c                                                         */

#if defined(PAN_ARCH) && PAN_ARCH >= 11
/* Set RUN_IDVS bit 55 (v11 only; default true; tests only change it). */
extern bool mali_idvs_bit55;
#endif

/* A primitive barrier inside the render pass (by-region dependencies). */
MALI_PER_ARCH_DECL(void, cmd_fb_barrier, (struct mali_cmd_buffer *cmd));

/*
 * A full-screen fragment draw on the vertex/tiler subqueue: RUN_FULLSCREEN
 * of the Draw descriptor `dcd` over `rect` of layers [base_layer,
 * base_layer + layer_count). Clobbers the scissor, tiler flags and tiler
 * context registers; the next draw rewrites them.
 *
 * A full-screen draw (clears, the in-pass primitive barrier) has no
 * vertex shader and no real vertices to begin with -- v11's RUN_FULLSCREEN
 * and v9's Fullscreen job both run a fixed hardware-generated quad over
 * the draw descriptor, no vertex fetch, no primitive topology -- so the
 * pass's provoking-vertex mode never affects one; it only has to read the
 * same Tiler Context as the pass's real draws.
 *
 * Not on v7, which has no Fullscreen job: mali_v7_cmd_meta_quads draws
 * these as Tiler jobs.
 */
#if !defined(PAN_ARCH) || PAN_ARCH >= 9
MALI_PER_ARCH_DECL(void, cmd_run_fullscreen,
                   (struct mali_cmd_buffer *cmd, const uint32_t *draw, uint64_t dcd,
                    const VkRect2D *rect, uint32_t base_layer, uint32_t layer_count));
#endif

/* ---------------------------------------------------------------------- */
/* mali_cmd_meta_gfx.c                                                     */

/*
 * Internal fragment shaders. A key says what each output does; the shader
 * reads its sources from resource table 0 (index 0: a sampler, 1 + i:
 * texture i in output order; on v7, which has no resource tables, sampler
 * 0 and texture i of the draw's own tables) and its constants from push
 * constants (struct mali_meta_fs_push).
 */
enum mali_meta_fs_op {
   MALI_META_FS_NONE = 0,
   MALI_META_FS_LOAD,          /* texel fetch at the fragment's position */
   MALI_META_FS_CLEAR,         /* the push-constant clear value */
   MALI_META_FS_CLEAR_IN_AREA, /* clear inside the push-constant rect, load outside */
   MALI_META_FS_BLIT,          /* inside the area: sample texture 0 at the
                                * transformed position; outside: fetch
                                * texture 1 (the target itself). On v7 also
                                * a z_op / s_op, with two textures each
                                * after the colour ones */
   MALI_META_FS_COPY,          /* raw copy into an AFBC target read as a
                                * uint format of its block size (on v7 in
                                * its copy format, copy_dst_fmt; on v7 also
                                * a z_op, into an AFBC depth target): inside the
                                * area, the source block at the fragment's
                                * position + copy_delta (texture 0 when
                                * copy_src_tex, else a raw surface in memory);
                                * outside, texture copy_src_tex ? 1 : 0 (the
                                * target itself). Render target 0 only. */
   MALI_META_FS_STORE,         /* v7: inside the area, the source block at the
                                * fragment's position + copy_delta (read as
                                * COPY reads it) stored raw into a surface in
                                * memory (linear or u-interleaved,
                                * store_tile_shift) at the fragment's
                                * position + store_delta; no colour output.
                                * Render target 0 only, with no target: the
                                * fragment-side image -> buffer and buffer ->
                                * image copies. */
   MALI_META_FS_COPY_OUT,      /* v7: inside the area, the source block at the
                                * fragment's position + copy_delta (read as
                                * COPY reads it) output raw as a uint colour;
                                * 0 outside. Render target 0 only: the
                                * image -> buffer copy through the tile
                                * buffer into the buffer seen as a linear
                                * render target (copy_to_buffer_rt). */
   MALI_META_FS_QUERY,         /* v7: vkCmdCopyQueryPoolResults on the fragment
                                * side, one fragment per query (query x + y *
                                * MALI_META_QUERY_ROW), what the compute copy
                                * writes (build_query_copy_nir); no colour
                                * output, render target 0 only, no target. */
   MALI_META_FS_RESOLVE,       /* inside the area, the multisampled texture 0
                                * (1 << ms_log2 samples) at the fragment's
                                * position + copy_delta resolved: colour by
                                * the average (float and normalized
                                * formats) or sample 0 (integer), depth and
                                * stencil by z_mode / s_mode; outside,
                                * texture 1 (the target itself). Render
                                * target 0, depth or stencil. */
};

/* MALI_META_FS_QUERY: queries per row of the pass. */
#define MALI_META_QUERY_ROW 256

enum mali_meta_fs_type {
   MALI_META_FS_FLOAT = 0,
   MALI_META_FS_UINT,
   MALI_META_FS_SINT,
};

struct mali_meta_fs_key {
   uint8_t rt_op[8];           /* enum mali_meta_fs_op */
   uint8_t rt_type[8];         /* enum mali_meta_fs_type */
   uint8_t z_op, s_op;
   uint8_t layered;            /* sources are arrays indexed by the layer */
   uint8_t copy_src_tex;       /* COPY: the source is texture 0 */
   uint8_t copy_elem_log2;     /* COPY: log2 of the block size in bytes */
   /* COPY on v7 (enum mali_meta_copy_fmt, RAW on v9 and v11): the format
    * an AFBC target is written in (dst) or an AFBC source read in (src). */
   uint8_t copy_dst_fmt, copy_src_fmt;
   uint8_t query_reports;      /* QUERY: 64-bit counters summed per query */
   /* COPY, COPY_OUT, STORE: raw surface offsets in 64 bits, as
    * mali_meta_copy_key::wide. */
   uint8_t copy_wide;
   /* log2 of the samples of the textures LOAD and CLEAR_IN_AREA read (0:
    * single-sampled). With samples the shader runs per sample and fetches
    * its own sample. */
   uint8_t ms_log2;
   /* RESOLVE of depth and of stencil: the VkResolveModeFlagBits. */
   uint8_t z_mode, s_mode;
};

/*
 * v7 compresses and decompresses AFBC by the render target or texture
 * format, so the uint format of the block size cannot stand in for the
 * plane's own as on v9 and v11: a copy into or out of an AFBC plane reads
 * or writes it in its own format (sRGB as UNORM) and the shader converts
 * to and from the block's bits. RAW: no conversion. One per format v7
 * makes AFBC (mali_image.c v7_afbc_format); the Z32_FLOAT depth plane is
 * R32F, read as a depth texture and written as the fragment's depth.
 */
enum mali_meta_copy_fmt {
   MALI_META_COPY_FMT_RAW = 0,
   MALI_META_COPY_FMT_R8,
   MALI_META_COPY_FMT_R8G8,
   MALI_META_COPY_FMT_R8G8B8A8,
   MALI_META_COPY_FMT_R32F,
   MALI_META_COPY_FMT_COUNT,
};

/* The pipe format of a copy format (RAW: PIPE_FORMAT_NONE). */
static inline enum pipe_format
mali_meta_copy_fmt_pipe(enum mali_meta_copy_fmt f)
{
   switch (f) {
   case MALI_META_COPY_FMT_R8: return PIPE_FORMAT_R8_UNORM;
   case MALI_META_COPY_FMT_R8G8: return PIPE_FORMAT_R8G8_UNORM;
   case MALI_META_COPY_FMT_R8G8B8A8: return PIPE_FORMAT_R8G8B8A8_UNORM;
   case MALI_META_COPY_FMT_R32F: return PIPE_FORMAT_R32_FLOAT;
   default: return PIPE_FORMAT_NONE;
   }
}

struct mali_meta_fs_push {
   /* Render area for CLEAR_IN_AREA, inclusive: min x, min y, max x, max y. */
   int32_t area[4];
   /* Blit: source = (x, y) * scale + offset, in normalized coordinates;
    * z = source layer. */
   float blit_scale[2];
   float blit_offset[2];
   float blit_layer;
   float clear_depth;
   uint32_t clear_stencil;
   /* v7: the layer a frame shader runs for (v7 has no frame argument, so
    * each layer has its own frame shader Draws). Unused on v9 and v11. */
   uint32_t layer;
   union {
      uint32_t clear_color[8][4];
      /* QUERY (no clears): struct meta_query_push of mali_cmd_copy.c. Here,
       * not after the other fields, to keep the block small: a fragment
       * shader's push constants have to fit its FAU words. */
      struct {
         uint64_t query_val, query_avail, query_dst;
         uint32_t query_val_stride, query_avail_stride, query_dst_stride;
         uint32_t query_count, query_flags, query_pad;
      };
   };
   /* COPY: source block = fragment position + delta (in blocks); a raw
    * source surface is addressed as the raw compute copy does
    * (mali_meta_copy_push), its block (0, 0) of layer 0 at copy_src. */
   int32_t copy_delta[2];
   uint32_t copy_row_stride;
   uint32_t copy_tile_shift;
   uint64_t copy_src;
   uint64_t copy_layer_stride;
   /* STORE: destination block = fragment position + delta, a surface
    * addressed as the raw compute copy does, its block (0, 0) at store_dst. */
   int32_t store_delta[2];
   uint32_t store_row_stride;
   uint32_t store_tile_shift;
   uint64_t store_dst;
};

/* The compiled shader for a key, cached for the device's lifetime. NULL on
 * failure (the command buffer gets VK_ERROR_OUT_OF_DEVICE_MEMORY). */
/* A resolve pass (mali_cmd_image.c): the multisampled `src` resolved into
 * `dst` (dst->mode for depth and stencil; colour by its format) over
 * `area` of dst, `layers` layers, src read at dst's position + (dx, dy).
 * aspect: which of colour, depth or stencil. */
MALI_PER_ARCH_DECL(void, cmd_resolve_pass,
                   (struct mali_cmd_buffer *cmd, VkImageAspectFlagBits aspect,
                    const struct mali_fb_resolve *src, const struct mali_fb_resolve *dst,
                    const VkRect2D *area, int32_t dx, int32_t dy, uint32_t layers));

/* The NIR of an internal fragment shader, before the driver's lowering
 * (for tests). */
MALI_PER_ARCH_DECL(struct nir_shader *, meta_fs_nir,
                   (struct mali_device *dev, const struct mali_meta_fs_key *key));
MALI_PER_ARCH_DECL(const struct mali_shader *, meta_fs_get,
                   (struct mali_cmd_buffer *cmd, const struct mali_meta_fs_key *key));
MALI_PER_ARCH_DECL(void, meta_gfx_finish, (struct mali_device *dev));

/*
 * Raw block copies between image planes and buffers (mali_cmd_image.c),
 * compute shaders over the blocks of the copy. A surface is addressed as
 * linear rows or as u-interleaved tiles of 2^tile_shift blocks square
 * (pan_tiling.c's layout; tile_shift 0 is linear).
 */
struct mali_meta_copy_push {
   uint64_t src, dst;
   uint64_t src_layer_stride, dst_layer_stride;
   uint32_t src_row_stride, dst_row_stride;
   int32_t src_x, src_y, dst_x, dst_y;
   uint32_t width, height;           /* blocks */
   uint32_t src_tile_shift, dst_tile_shift;
};

#define MALI_META_COPY_WG 8

enum mali_meta_copy_kind {
   /* One block per invocation, read raw from memory. */
   MALI_META_COPY_RAW,
   /* Linear -> u-interleaved (tile shift 4), one 4x4 group of blocks per
    * invocation, blocks of 1, 2 or 4 bytes. The 16 blocks of an aligned
    * 4x4 group are contiguous in a u-interleaved tile, so each invocation
    * stores them with one to four 16-byte stores. width and height in the
    * push are in groups; dst_x and dst_y must be multiples of 4. */
   MALI_META_COPY_QUAD,
   /* One block per invocation, read through texture 0 (a 2D array of the
    * copied layers) at (src_x + x, src_y + y, z): for AFBC sources, which
    * have no raw addressing. v9 and later read it in the uint format of
    * the block size; v7 reads it in the copy format `fmt` (not RAW) and
    * packs it into the block's bits, because v7 cannot read an AFBC plane
    * in the uint format of its block size. */
   MALI_META_COPY_TEX,
   /* TEX into a linear destination (dst_tile_shift 0), four blocks of a
    * row per invocation: blocks 4x to 4x + 3. width in the push is still
    * in blocks; a row whose width is not a multiple of 4 ends in an
    * invocation that stores fewer. */
   MALI_META_COPY_TEX_X4,
   MALI_META_COPY_KIND_COUNT,
};

struct mali_meta_copy_key {
   uint8_t kind;        /* enum mali_meta_copy_kind */
   uint8_t elem_log2;   /* log2 of the block size in bytes; v7 TEX, TEX_X4: unused */
   uint8_t fmt;         /* v7 TEX, TEX_X4: enum mali_meta_copy_fmt; else RAW */
   /* Surface offsets in 64 bits. Without it they are computed in 32 bits,
    * which the caller has checked with mali_meta_offsets_fit32. */
   uint8_t wide;
};

/*
 * One past the last byte, counted from block (0, 0) of the first layer,
 * that blocks [x, x + w) x [y, y + h) of layers [0, layers) of a surface
 * reach as the copy shaders address it. For a u-interleaved surface the
 * last tile is counted whole. w, h and layers are not 0.
 */
static inline uint64_t
mali_meta_surface_end(uint64_t layer_stride, uint32_t row_stride, uint32_t tile_shift,
                      unsigned elem, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                      uint32_t layers)
{
   const uint64_t tx = ((uint64_t)x + w - 1) >> tile_shift;
   const uint64_t ty = ((uint64_t)y + h - 1) >> tile_shift;
   return ty * row_stride + ((tx + 1) << (2 * tile_shift)) * elem +
          (uint64_t)(layers - 1) * layer_stride;
}

/* Whether a surface ending at `end` (mali_meta_surface_end) has every
 * offset, and every partial sum of one, below 2^32: the copy shaders may
 * then compute them in 32 bits. Allocations reach 8 GiB, so a copy can
 * span more. */
static inline bool
mali_meta_offsets_fit32(uint64_t end)
{
   return end <= (UINT64_C(1) << 32);
}

/* The copy shader for a key, cached for the device's lifetime. NULL on
 * failure (the command buffer gets VK_ERROR_OUT_OF_DEVICE_MEMORY). */
MALI_PER_ARCH_DECL(const struct mali_shader *, meta_copy_shader,
                   (struct mali_cmd_buffer *cmd, const struct mali_meta_copy_key *key));
/* Its NIR, before the driver's lowering. */
MALI_PER_ARCH_DECL(struct nir_shader *, meta_copy_nir,
                   (struct mali_device *dev, const struct mali_meta_copy_key *key));

/* Frame shader Draw descriptors of a framebuffer descriptor: colour preload,
 * depth/stencil preload, post-frame (panvk's slots 0, 1, 2). On v7 every
 * layer has its own three, layer after layer (mali_fb.c fb_build). */
#define MALI_FRAME_SHADER_DCDS 3

/*
 * Pack into `out` (a Draw descriptor, 64-byte aligned) the frame-shader or
 * full-screen draw that runs `fs` with `key`'s outputs over the current
 * render pass. `textures` are packed Texture descriptors in output order
 * (one per output that reads), `sampler` a packed Sampler (NULL: nearest).
 * False on failure.
 *
 * v7: for a frame shader, `out` is its slot in layer 0's triple and one
 * Draw per layer is written, MALI_FRAME_SHADER_DCDS Draws apart, with the
 * layer in its push constants. Otherwise `out` is a CPU template of a
 * Tiler job's Draw section, completed per job by mali_v7_cmd_meta_quads.
 */
MALI_PER_ARCH_DECL(bool, meta_fs_dcd,
                   (struct mali_cmd_buffer *cmd, const struct mali_shader *fs,
                    const struct mali_meta_fs_key *key, const struct mali_meta_fs_push *push,
                    const uint32_t (*textures)[8], unsigned texture_count,
                    const uint32_t *sampler, bool frame_shader, void *out));

/* A 2D (array) Texture descriptor for one level and a layer range of an
 * image plane, read as `format` (mali_image_view.c). The plane
 * descriptors go into command-buffer memory. False on failure. */
MALI_PER_ARCH_DECL(bool, cmd_pack_plane_texture,
                   (struct mali_cmd_buffer *cmd, const struct mali_image *image,
                    unsigned plane, enum pipe_format format, unsigned level,
                    unsigned first_layer, unsigned layer_count, uint32_t out[8]));

#endif
