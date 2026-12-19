/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * Image transfers ARMSX2 records:
 *
 *  - vkCmdCopyImage, vkCmdCopyBufferToImage, vkCmdCopyImageToBuffer: raw
 *    block copies in a compute shader that addresses linear and
 *    u-interleaved surfaces itself (mali_meta_copy_shader), on the compute
 *    subqueue like the buffer copies (the blob copies with compute too).
 *    Their surface offsets are 32-bit unless the copy reaches 4 GiB from a
 *    surface's base (surface_fits32), which an 8 GiB allocation allows.
 *    Compressed images copy whole blocks. Aligned tiled 32-bit colour
 *    readbacks use a texture fetch to do the tile addressing.
 *  - vkCmdClearColorImage, vkCmdClearDepthStencilImage: a render pass per
 *    mip level that clears through the tile buffer and draws nothing, so
 *    only a fragment job runs (no tiler work, no heap-counter steps).
 *  - vkCmdBlitImage: a render pass on the destination whose frame shader
 *    samples the source inside the destination rectangle and reloads the
 *    destination outside it; one fragment job, no tiler work.
 *
 * AFBC images (render targets and depth buffers) have no raw addressing,
 * so copies that touch one go another way, as panvk's
 * (copy_to_image_use_gfx_pipeline, panvk_meta_copy_get_image_properties):
 *
 *  - into an AFBC plane: a render pass on it whose frame shader writes the
 *    source blocks as a uint format of the block size (the tile buffer
 *    compresses them); the source is read through the texture unit if it
 *    is AFBC too, else raw from memory;
 *  - out of an AFBC plane into anything else: the compute copy with the
 *    source read through the texture unit (texel fetch, same uint format).
 *
 * Depth and stencil planes are copied as colour (R32_UINT / R8_UINT), as
 * panvk does; the compression mode stays the plane's.
 *
 * Built per arch. On the job manager (v7 and v9) the transfer passes are
 * marked as fragment-side transfers of their batch (barriers from transfer
 * stages wait for them, mali_jm.h). On v9 an image -> image copy whose
 * compute job would close the open batch (a barrier makes it wait for this
 * batch's fragment work, typically a copy of what a pass just rendered) is
 * done by the fragment-side copy pass instead, which stays in the batch
 * behind a barrier in its fragment chain.
 *
 * On v7 (Bifrost) the blit pass also blits depth and stencil and the
 * slices of 3D images (blit_region_v7), and an unscaled, unflipped blit
 * between identical uncompressed, non-AFBC formats of 1, 2, 4, 8 or
 * 16-byte texels is the compute copy instead. v7 compresses and
 * decompresses AFBC by the render target's and the texture's format, so
 * the two AFBC paths read and write an AFBC plane in its own format and
 * convert to and from the block's bits in the shader (mali_meta_copy_fmt);
 * an AFBC depth plane is written as the copy pass's depth target. Blits
 * and clears work in the image's own format.
 * The copy pass writes its target through a copy format (v7_copy_fmt),
 * which only the AFBC formats have, so image copies into other planes
 * never take the fragment-side copy pass.
 */

#if PAN_ARCH >= 10
#include "mali_cmd_buffer.h"
#else
#include "mali_jm.h"
#endif

#include <string.h>

#include "drm-uapi/drm_fourcc.h"
#include "util/format/u_format.h"
#include "util/u_math.h"
#include "vk_buffer.h"
#include "vk_format.h"
#include "vk_image.h"
#include "vk_log.h"

#include "mali_arch.h"
#include "mali_image.h"
#if PAN_ARCH >= 10
#include "mali_queue.h"
#endif
#include "mali_vk.h"

/* ---------------------------------------------------------------------- */
/* Surfaces                                                                */

struct copy_surface {
   uint64_t base;          /* block (0, 0) of the first layer */
   uint64_t layer_stride;
   uint32_t row_stride;
   uint32_t tile_shift;    /* 0 linear, 4 (texels) or 2 (compressed blocks) */
   unsigned block_w, block_h, block_bytes;
};

static unsigned
aspect_plane(const struct mali_image *img, VkImageAspectFlags aspect)
{
   return mali_image_aspect_plane(img, aspect);
}

static void
image_surface(const struct mali_image *img, VkImageAspectFlags aspect, unsigned level,
              unsigned layer, struct copy_surface *s)
{
   const unsigned plane = aspect_plane(img, aspect);
   const struct mali_image_plane *p = &img->planes[plane];
   const struct mali_image_slice *sl = &p->layout.slices[level];
   const enum pipe_format f = p->format;

   s->block_w = util_format_get_blockwidth(f);
   s->block_h = util_format_get_blockheight(f);
   s->block_bytes = util_format_get_blocksize(f);
   s->row_stride = sl->row_stride;
   if (img->vk.image_type == VK_IMAGE_TYPE_3D) {
      s->layer_stride = sl->surface_stride;
      s->base = img->base + sl->offset + (uint64_t)layer * sl->surface_stride;
   } else {
      s->layer_stride = p->layout.array_stride;
      s->base = img->base + sl->offset + (uint64_t)layer * p->layout.array_stride;
   }
   if (img->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR)
      s->tile_shift = 0;
   else
      s->tile_shift = util_format_is_compressed(f) ? 2 : 4;
}

/* The buffer side of a buffer/image copy: rows of blocks of the image
 * plane's format (the stencil aspect is one byte, depth four for D32). */
static void
buffer_surface(const struct vk_buffer *buf, const VkBufferImageCopy2 *r,
               const struct copy_surface *img, struct copy_surface *s)
{
   const uint32_t row_len = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
   const uint32_t img_h = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
   *s = *img;
   s->base = vk_buffer_address(buf, r->bufferOffset);
   s->tile_shift = 0;
   s->row_stride = DIV_ROUND_UP(row_len, img->block_w) * img->block_bytes;
   s->layer_stride = (uint64_t)DIV_ROUND_UP(img_h, img->block_h) * s->row_stride;
}

/* Whether the copy shaders may address blocks [x, x + w) x [y, y + h) of
 * layers [0, layers) of s with 32-bit offsets. w, h and layers are not 0. */
static bool
surface_fits32(const struct copy_surface *s, int x, int y, uint32_t w, uint32_t h,
               uint32_t layers)
{
   return mali_meta_offsets_fit32(mali_meta_surface_end(s->layer_stride, s->row_stride,
                                                        s->tile_shift, s->block_bytes, x, y,
                                                        w, h, layers));
}

static void
dispatch_copy(struct mali_cmd_buffer *cmd, const struct copy_surface *src, int sx, int sy,
              const struct copy_surface *dst, int dx, int dy, uint32_t w_blocks,
              uint32_t h_blocks, uint32_t layers)
{
   if (!w_blocks || !h_blocks || !layers)
      return;
   const unsigned bytes = src->block_bytes;
   if (!util_is_power_of_two_nonzero(bytes) || bytes > 16) {
      vk_logw(VK_LOG_OBJS(cmd), "malisx2: copies of %u-byte blocks are not supported", bytes);
      return;
   }
   const bool wide = !surface_fits32(src, sx, sy, w_blocks, h_blocks, layers) ||
                     !surface_fits32(dst, dx, dy, w_blocks, h_blocks, layers);
   /* Linear -> u-interleaved at an aligned spot: the 4x4 groups go through
    * the quad copy, the ragged right and bottom edges through this one. */
   if (bytes <= 4 && src->tile_shift == 0 && dst->tile_shift == 4 && !(dx & 3) && !(dy & 3) &&
       w_blocks >= 4 && h_blocks >= 4) {
      const struct mali_meta_copy_key qk = {
         .kind = MALI_META_COPY_QUAD,
         .elem_log2 = util_logbase2(bytes),
         .wide = wide,
      };
      const struct mali_shader *q = MALI_PER_ARCH(meta_copy_shader)(cmd, &qk);
      if (!q)
         return;
      const uint32_t qw = w_blocks / 4, qh = h_blocks / 4;
      struct mali_meta_copy_push qp = {
         .src = src->base,
         .dst = dst->base,
         .src_layer_stride = src->layer_stride,
         .dst_layer_stride = dst->layer_stride,
         .src_row_stride = src->row_stride,
         .dst_row_stride = dst->row_stride,
         .src_x = sx,
         .src_y = sy,
         .dst_x = dx,
         .dst_y = dy,
         .width = qw,
         .height = qh,
         .src_tile_shift = src->tile_shift,
         .dst_tile_shift = dst->tile_shift,
      };
      const uint32_t qbase[3] = {0, 0, 0};
      const uint32_t qgroups[3] = {DIV_ROUND_UP(qw, MALI_META_COPY_WG),
                                   DIV_ROUND_UP(qh, MALI_META_COPY_WG), layers};
      MALI_PER_ARCH(cmd_dispatch_shader)(cmd, q, NULL, &qp, sizeof(qp), qbase, qgroups);
      const uint32_t cw = qw * 4, ch = qh * 4;
      if (cw < w_blocks)
         dispatch_copy(cmd, src, sx + cw, sy, dst, dx + cw, dy, w_blocks - cw, h_blocks, layers);
      if (ch < h_blocks)
         dispatch_copy(cmd, src, sx, sy + ch, dst, dx, dy + ch, cw, h_blocks - ch, layers);
      return;
   }

   const struct mali_meta_copy_key key = {
      .kind = MALI_META_COPY_RAW,
      .elem_log2 = util_logbase2(bytes),
      .wide = wide,
   };
   const struct mali_shader *s = MALI_PER_ARCH(meta_copy_shader)(cmd, &key);
   if (!s)
      return;

   struct mali_meta_copy_push push = {
      .src = src->base,
      .dst = dst->base,
      .src_layer_stride = src->layer_stride,
      .dst_layer_stride = dst->layer_stride,
      .src_row_stride = src->row_stride,
      .dst_row_stride = dst->row_stride,
      .src_x = sx,
      .src_y = sy,
      .dst_x = dx,
      .dst_y = dy,
      .width = w_blocks,
      .height = h_blocks,
      .src_tile_shift = src->tile_shift,
      .dst_tile_shift = dst->tile_shift,
   };
   const uint32_t base[3] = {0, 0, 0};
   const uint32_t groups[3] = {DIV_ROUND_UP(w_blocks, MALI_META_COPY_WG),
                               DIV_ROUND_UP(h_blocks, MALI_META_COPY_WG), layers};
   MALI_PER_ARCH(cmd_dispatch_shader)(cmd, s, NULL, &push, sizeof(push), base, groups);
}

/* An internal render pass (image clear, blit, fragment-side copy). */
static void
transfer_pass(struct mali_cmd_buffer *cmd, const struct mali_render_desc *d)
{
   MALI_PER_ARCH(cmd_render_begin)(cmd, d);
   MALI_PER_ARCH(cmd_render_end)(cmd);
#if PAN_ARCH < 10
   mali_jm_cmd_mark_frag_transfer(cmd);
#endif
}

/* ---------------------------------------------------------------------- */
/* Copies that touch AFBC                                                  */

/* The uint format of a block size (vk_meta_get_uint_format_for_blk_size). */
static enum pipe_format
uint_format(unsigned bytes)
{
   switch (bytes) {
   case 1: return PIPE_FORMAT_R8_UINT;
   case 2: return PIPE_FORMAT_R16_UINT;
   case 4: return PIPE_FORMAT_R32_UINT;
   case 8: return PIPE_FORMAT_R32G32_UINT;
   default: return PIPE_FORMAT_R32G32B32A32_UINT;
   }
}

/* How a copy reads a plane through the texture unit: its block as uint;
 * stencil as stencil (the stencil preload reads it the same way). */
static enum pipe_format
copy_read_format(const struct mali_image *img, unsigned plane)
{
   const enum pipe_format f = img->planes[plane].format;
#if PAN_ARCH < 9
   /* v7 decompresses by the texture's format: an AFBC plane is read in its
    * own (linear) format and converted to bits in the shader. */
   if (mali_image_is_afbc(img))
      return util_format_linear(f);
#endif
   if (f == PIPE_FORMAT_S8_UINT)
      return f;
   return uint_format(util_format_get_blocksize(f));
}

#if PAN_ARCH < 9
/* The copy format of a v7 AFBC plane (mali_cmd_gfx.h): its own format,
 * sRGB read and written as UNORM so the bits pass unchanged. */
static enum mali_meta_copy_fmt
v7_copy_fmt(const struct mali_image *img, unsigned plane)
{
   switch (util_format_linear(img->planes[plane].format)) {
   case PIPE_FORMAT_R8_UNORM: return MALI_META_COPY_FMT_R8;
   case PIPE_FORMAT_R8G8_UNORM: return MALI_META_COPY_FMT_R8G8;
   case PIPE_FORMAT_R8G8B8A8_UNORM: return MALI_META_COPY_FMT_R8G8B8A8;
   case PIPE_FORMAT_Z32_FLOAT: return MALI_META_COPY_FMT_R32F;
   default:
      /* v7_afbc_format (mali_image.c) admits no other format. */
      UNREACHABLE("no v7 AFBC copy format");
   }
}
#endif

/* The source of a copy into an AFBC plane: an AFBC image plane (read as a
 * texture) or a raw surface. Block coordinates. */
struct copy_src {
   const struct mali_image *img;    /* AFBC source, or NULL for raw */
   unsigned plane, level, layer;
   struct copy_surface raw;
   int x, y;
};

static bool
rects_overlap(int ax0, int ay0, int ax1, int ay1, int bx0, int by0, int bx1, int by1)
{
   return ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1;
}

static void copy_from_texture(struct mali_cmd_buffer *cmd, const struct mali_image *img,
                              unsigned plane, unsigned level, unsigned layer, int sx, int sy,
                              const struct copy_surface *dst, int dx, int dy, uint32_t w,
                              uint32_t h, uint32_t layers);

/*
 * Blocks [dx, dx + w) x [dy, dy + h) of layers [layer, layer + layers) of an
 * AFBC plane from `src`: a render pass over the rectangle (grown to whole
 * superblocks, the rest reloaded) with the COPY frame shader. On v9 also
 * the fragment-side copy into any colour plane (copy_on_fragment).
 */
static void
copy_to_afbc(struct mali_cmd_buffer *cmd, const struct mali_image *img, unsigned plane,
             unsigned level, unsigned layer, int dx, int dy, uint32_t w, uint32_t h,
             uint32_t layers, const struct copy_src *src)
{
   if (!w || !h || !layers)
      return;
   const unsigned elem = util_format_get_blocksize(img->planes[plane].format);

   /* A copy inside one image whose source shares superblocks with what the
    * pass writes would read blocks while other tiles rewrite them: go
    * through memory. */
   if (src->img == img && src->plane == plane && src->level == level &&
       rects_overlap(ROUND_DOWN_TO(src->x, 16), ROUND_DOWN_TO(src->y, 16),
                     ALIGN_POT(src->x + w, 16), ALIGN_POT(src->y + h, 16),
                     ROUND_DOWN_TO(dx, 16), ROUND_DOWN_TO(dy, 16), ALIGN_POT(dx + w, 16),
                     ALIGN_POT(dy + h, 16)) &&
       src->layer < layer + layers && layer < src->layer + layers) {
      const uint64_t row = (uint64_t)w * elem, size = row * h * layers;
      struct mali_ptr tmp = mali_cmd_alloc(cmd, size, 64);
      if (!tmp.cpu)
         return;
      struct copy_src bounce = {
         .raw = {.base = tmp.gpu, .layer_stride = row * h, .row_stride = row,
                 .tile_shift = 0, .block_w = 1, .block_h = 1, .block_bytes = elem},
      };
      copy_from_texture(cmd, src->img, src->plane, src->level, src->layer, src->x, src->y,
                        &bounce.raw, 0, 0, w, h, layers);
#if PAN_ARCH < 10
      mali_jm_cmd_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                          VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                          VK_ACCESS_2_SHADER_READ_BIT);
#else
      const VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      struct mali_cs_deps deps = {0};
      mali_cmd_add_deps(cmd, &dep, &deps);
      mali_cmd_emit_barrier(cmd, &deps);
#endif
      copy_to_afbc(cmd, img, plane, level, layer, dx, dy, w, h, layers, &bounce);
      return;
   }

   struct mali_meta_fs_key key = {
      .layered = layers > 1,
      .copy_src_tex = src->img != NULL,
      .copy_elem_log2 = util_logbase2(elem),
      .copy_wide = !src->img && !surface_fits32(&src->raw, src->x, src->y, w, h, layers),
   };
   key.rt_op[0] = MALI_META_FS_COPY;
   key.rt_type[0] = MALI_META_FS_UINT;
#if PAN_ARCH < 9
   /* v7: an AFBC target and source in their own formats, the bits
    * converted in the shader (mali_meta_copy_fmt). A depth plane is
    * compressed by the depth writeback, so it is written as the pass's
    * depth target, not as a colour target. */
   const enum pipe_format target_format = util_format_linear(img->planes[plane].format);
   const bool depth = util_format_is_depth_or_stencil(target_format);
   key.rt_type[0] = MALI_META_FS_FLOAT;
   key.copy_dst_fmt = v7_copy_fmt(img, plane);
   if (src->img)
      key.copy_src_fmt = v7_copy_fmt(src->img, src->plane);
   if (depth) {
      key.rt_op[0] = MALI_META_FS_NONE;
      key.z_op = MALI_META_FS_COPY;
   }
#endif

   struct mali_meta_fs_push push = {
      .area = {dx, dy, dx + (int32_t)w - 1, dy + (int32_t)h - 1},
      .copy_delta = {src->x - dx, src->y - dy},
      .copy_row_stride = src->raw.row_stride,
      .copy_tile_shift = src->raw.tile_shift,
      .copy_src = src->raw.base,
      .copy_layer_stride = src->raw.layer_stride,
   };

   uint32_t tex[2][8];
   unsigned ntex = 0;
   if (src->img &&
       !MALI_PER_ARCH(cmd_pack_plane_texture)(cmd, src->img, src->plane,
                                              copy_read_format(src->img, src->plane), src->level,
                                              src->layer, layers, tex[ntex++]))
      goto oom;
   if (!MALI_PER_ARCH(cmd_pack_plane_texture)(cmd, img, plane, copy_read_format(img, plane), level,
                                              layer, layers, tex[ntex++]))
      goto oom;

   const struct mali_render_blit blit = {
      .key = &key,
      .push = &push,
      .textures = (const uint32_t(*)[8])tex,
      .texture_count = ntex,
   };
   struct mali_render_desc d = {
      .width = u_minify(img->vk.extent.width, level),
      .height = u_minify(img->vk.extent.height, level),
      .area = {{dx, dy}, {w, h}},
      .layer_count = layers,
      .rt_count = 1,
      .blit = &blit,
   };
   const struct mali_fb_target t = {
      .image = img,
      .plane = plane,
      .level = level,
      .layer = layer,
#if PAN_ARCH < 9
      .format = target_format,
#else
      .format = uint_format(elem),
#endif
      .load = MALI_ATT_LOAD_DONT_CARE,
      .store = true,
      .always_write = true,
   };
#if PAN_ARCH < 9
   if (depth) {
      d.rt_count = 0;
      d.z = t;
   } else
#endif
      d.rt[0] = t;
   transfer_pass(cmd, &d);
   return;

oom:
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
}

#if PAN_ARCH < 9
/*
 * v7: an image -> buffer copy out of a plane a render pass writes (colour
 * or depth/stencil attachment), done by a fragment-side pass over the
 * source rectangle whose frame shader stores each block into the buffer
 * (MALI_META_FS_STORE) instead of the compute copy.
 *
 * Such a copy usually reads what the pass before it just rendered (a
 * render target written back to memory, Vita3K's surface sync). The
 * compute copy would wait on the vtc slot for that pass's fragment work,
 * and every later vtc atom waits behind it in the slot order, so no later
 * pass could tile while the earlier ones shade. On the fragment slot the
 * copy follows the rendering in the slot order and holds up no tiling. It
 * is a fragment-side transfer of its batch, which barriers from transfer
 * stages wait for (mali_jm.h).
 *
 * One layer of a 2D image, uncompressed blocks of 1 to 16 bytes into a
 * linear buffer; anything else keeps the compute copy. False when it does
 * not apply.
 */
static bool
copy_to_buffer_frag(struct mali_cmd_buffer *cmd, const struct mali_image *img, unsigned plane,
                    unsigned level, unsigned layer, int sx, int sy,
                    const struct copy_surface *src, const struct copy_surface *dst, uint32_t w,
                    uint32_t h, uint32_t layers)
{
   /* A plane a render pass writes, or any plane while the compute copy
    * would wait for fragment work (it was just blitted or copied on the
    * fragment side: Vita3K's surface sync blits into a staging image and
    * copies that out). */
   if (!((img->vk.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) ||
         mali_jm_cmd_transfer_waits_frag(cmd)) ||
       img->vk.image_type != VK_IMAGE_TYPE_2D || layers != 1 || src->block_w != 1 ||
       src->block_h != 1 || !util_is_power_of_two_nonzero(src->block_bytes) ||
       src->block_bytes > 16 || !w || !h)
      return false;
   const bool afbc = mali_image_is_afbc(img);

   struct mali_meta_fs_key key = {
      .copy_src_tex = afbc,
      .copy_elem_log2 = util_logbase2(src->block_bytes),
      .copy_wide = (!afbc && !surface_fits32(src, sx, sy, w, h, 1)) ||
                   !surface_fits32(dst, 0, 0, w, h, 1),
   };
   key.rt_op[0] = MALI_META_FS_STORE;
   key.rt_type[0] = MALI_META_FS_UINT;
   if (afbc)
      key.copy_src_fmt = v7_copy_fmt(img, plane);

   struct mali_meta_fs_push push = {
      .area = {sx, sy, sx + (int32_t)w - 1, sy + (int32_t)h - 1},
      .copy_row_stride = src->row_stride,
      .copy_tile_shift = src->tile_shift,
      .copy_src = src->base,
      .copy_layer_stride = src->layer_stride,
      .store_delta = {-sx, -sy},
      .store_row_stride = dst->row_stride,
      .store_tile_shift = dst->tile_shift,
      .store_dst = dst->base,
   };

   uint32_t tex[1][8];
   unsigned ntex = 0;
   if (afbc) {
      if (!MALI_PER_ARCH(cmd_pack_plane_texture)(cmd, img, plane, copy_read_format(img, plane),
                                                 level, layer, 1, tex[ntex++])) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return true;
      }
   }
   const struct mali_render_blit blit = {
      .key = &key,
      .push = &push,
      .textures = (const uint32_t(*)[8])tex,
      .texture_count = ntex,
   };
   struct mali_render_desc d = {
      .width = u_minify(img->vk.extent.width, level),
      .height = u_minify(img->vk.extent.height, level),
      .area = {{sx, sy}, {w, h}},
      .layer_count = 1,
      .rt_count = 0,
      .blit = &blit,
   };
   transfer_pass(cmd, &d);
   return true;
}
#endif

#if PAN_ARCH < 9
/*
 * v7: an image -> buffer copy into a linear buffer done as a render pass
 * whose target is the buffer itself, seen as a linear image of the copy's
 * size: the frame shader outputs each source block as a uint colour
 * (MALI_META_FS_COPY_OUT) and the tile write-back stores whole rows of the
 * tile. copy_to_buffer_frag's stores go out one block per fragment through
 * the load/store unit; a linear write-back moves the same bytes in
 * burst-sized rows (0.2 ms less for Vita3K's 512x1024 surface sync on the
 * G52). Linear render targets want a 64-byte
 * aligned base and row stride and blocks of 1 to 8 bytes; anything else
 * returns false and copy_to_buffer_frag runs. Same conditions as that one
 * otherwise (callers try this first).
 */
static bool
copy_to_buffer_rt(struct mali_cmd_buffer *cmd, const struct mali_image *img, unsigned plane,
                  unsigned level, unsigned layer, int sx, int sy, const struct copy_surface *src,
                  const struct copy_surface *dst, uint32_t w, uint32_t h, uint32_t layers)
{
   const unsigned elem = src->block_bytes;
   if (!((img->vk.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) ||
         mali_jm_cmd_transfer_waits_frag(cmd)) ||
       img->vk.image_type != VK_IMAGE_TYPE_2D || layers != 1 || src->block_w != 1 ||
       src->block_h != 1 || !util_is_power_of_two_nonzero(elem) || elem > 8 || !w || !h ||
       w > 16384 || h > 16384 || dst->tile_shift || (dst->base & 63) || (dst->row_stride & 63) ||
       dst->row_stride < (uint64_t)w * elem)
      return false;
   const bool afbc = mali_image_is_afbc(img);
   /* Fetch a tiled 32-bit color texel as R32_UINT. The texture unit does
    * the u-interleaved addressing and preserves all 32 bits. */
   const bool sample_src = afbc || (src->tile_shift == 4 && elem == 4 &&
                                   !util_format_is_depth_or_stencil(img->planes[plane].format));

   /* The target: lives as long as the command buffer, like the
    * descriptors built from it. */
   struct mali_ptr mem = mali_cmd_alloc(cmd, sizeof(struct mali_image), 8);
   if (!mem.cpu)
      return false;
   struct mali_image *target = mem.cpu;
   memset(target, 0, sizeof(*target));
   target->vk.image_type = VK_IMAGE_TYPE_2D;
   target->vk.drm_format_mod = DRM_FORMAT_MOD_LINEAR;
   target->vk.extent = (VkExtent3D){w, h, 1};
   target->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   target->vk.mip_levels = 1;
   target->vk.array_layers = 1;
   target->plane_count = 1;
   target->planes[0].format = uint_format(elem);
   target->planes[0].layout.slices[0].row_stride = dst->row_stride;
   target->planes[0].layout.slices[0].surface_stride = (uint64_t)dst->row_stride * h;
   target->planes[0].layout.slices[0].size = (uint64_t)dst->row_stride * h;
   target->planes[0].layout.array_stride = (uint64_t)dst->row_stride * h;
   target->base = dst->base;

   struct mali_meta_fs_key key = {
      .copy_src_tex = sample_src,
      .copy_elem_log2 = util_logbase2(elem),
      .copy_wide = !sample_src && !surface_fits32(src, sx, sy, w, h, 1),
   };
   key.rt_op[0] = MALI_META_FS_COPY_OUT;
   key.rt_type[0] = MALI_META_FS_UINT;
   if (afbc)
      key.copy_src_fmt = v7_copy_fmt(img, plane);

   struct mali_meta_fs_push push = {
      .area = {0, 0, (int32_t)w - 1, (int32_t)h - 1},
      .copy_delta = {sx, sy},
      .copy_row_stride = src->row_stride,
      .copy_tile_shift = src->tile_shift,
      .copy_src = src->base,
      .copy_layer_stride = src->layer_stride,
   };

   uint32_t tex[1][8];
   unsigned ntex = 0;
   if (sample_src) {
      if (!MALI_PER_ARCH(cmd_pack_plane_texture)(cmd, img, plane, copy_read_format(img, plane),
                                                 level, layer, 1, tex[ntex++])) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return true;
      }
   }
   const struct mali_render_blit blit = {
      .key = &key,
      .push = &push,
      .textures = (const uint32_t(*)[8])tex,
      .texture_count = ntex,
   };
   struct mali_render_desc d = {
      .width = w,
      .height = h,
      .area = {{0, 0}, {w, h}},
      .layer_count = 1,
      .rt_count = 1,
      .blit = &blit,
   };
   d.rt[0] = (struct mali_fb_target){
      .image = target,
      .format = uint_format(elem),
      .load = MALI_ATT_LOAD_DONT_CARE,
      .store = true,
      .always_write = true,
   };
   transfer_pass(cmd, &d);
   return true;
}

/*
 * v7: a buffer -> image copy that the compute copy would do while it has to
 * wait for fragment work (a texture upload into an image that passes
 * before it sampled), done by a fragment-side pass over the destination
 * blocks whose frame shader stores each block from the buffer into the
 * image's own layout (MALI_META_FS_STORE). Why: copy_to_buffer_frag. A
 * fresh image's first copy waits for nothing and keeps the compute copy.
 *
 * One layer of a 2D, non-AFBC plane (compressed images in whole blocks),
 * blocks of 1 to 16 bytes; anything else keeps the compute copy. False
 * when it does not apply.
 */
static bool
copy_to_image_frag(struct mali_cmd_buffer *cmd, const struct mali_image *img, unsigned level,
                   const struct copy_surface *src, const struct copy_surface *dst, int dx,
                   int dy, uint32_t w, uint32_t h, uint32_t layers)
{
   if (cmd->jm.xfer_fresh || !mali_jm_cmd_transfer_waits_frag(cmd) || mali_image_is_afbc(img) ||
       img->vk.image_type != VK_IMAGE_TYPE_2D || layers != 1 ||
       !util_is_power_of_two_nonzero(dst->block_bytes) || dst->block_bytes > 16 || src->tile_shift ||
       !w || !h)
      return false;

   struct mali_meta_fs_key key = {
      .copy_elem_log2 = util_logbase2(dst->block_bytes),
      .copy_wide = !surface_fits32(src, 0, 0, w, h, 1) || !surface_fits32(dst, dx, dy, w, h, 1),
   };
   key.rt_op[0] = MALI_META_FS_STORE;
   key.rt_type[0] = MALI_META_FS_UINT;
   struct mali_meta_fs_push push = {
      .area = {dx, dy, dx + (int32_t)w - 1, dy + (int32_t)h - 1},
      .copy_delta = {-dx, -dy},
      .copy_row_stride = src->row_stride,
      .copy_tile_shift = 0,
      .copy_src = src->base,
      .copy_layer_stride = src->layer_stride,
      .store_row_stride = dst->row_stride,
      .store_tile_shift = dst->tile_shift,
      .store_dst = dst->base,
   };
   const struct mali_render_blit blit = {
      .key = &key,
      .push = &push,
   };
   /* The pass is over the plane's blocks, one fragment per block. */
   struct mali_render_desc d = {
      .width = DIV_ROUND_UP(u_minify(img->vk.extent.width, level), dst->block_w),
      .height = DIV_ROUND_UP(u_minify(img->vk.extent.height, level), dst->block_h),
      .area = {{dx, dy}, {w, h}},
      .layer_count = 1,
      .rt_count = 0,
      .blit = &blit,
   };
   transfer_pass(cmd, &d);
   return true;
}
#endif

/* Blocks of a texture into a raw surface: the compute copy reading
 * through the texture unit: four blocks per invocation into a linear
 * surface (a buffer or a linear image), one into a u-interleaved one. */
static void
copy_from_texture(struct mali_cmd_buffer *cmd, const struct mali_image *img, unsigned plane,
                  unsigned level, unsigned layer, int sx, int sy, const struct copy_surface *dst,
                  int dx, int dy, uint32_t w, uint32_t h, uint32_t layers)
{
   if (!w || !h || !layers)
      return;
   const bool x4 = dst->tile_shift == 0;
   struct mali_meta_copy_key key = {
      .kind = x4 ? MALI_META_COPY_TEX_X4 : MALI_META_COPY_TEX,
      .wide = !surface_fits32(dst, dx, dy, w, h, layers),
   };
#if PAN_ARCH < 9
   /* v7: read in the plane's own format, packed into bits in the shader. */
   key.fmt = v7_copy_fmt(img, plane);
#else
   key.elem_log2 = util_logbase2(util_format_get_blocksize(img->planes[plane].format));
#endif
   const struct mali_shader *s = MALI_PER_ARCH(meta_copy_shader)(cmd, &key);
   if (!s)
      return;

   uint32_t tex[8];
   if (!MALI_PER_ARCH(cmd_pack_plane_texture)(cmd, img, plane, copy_read_format(img, plane), level,
                                              layer, layers, tex)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   const struct mali_meta_copy_push push = {
      .dst = dst->base,
      .dst_layer_stride = dst->layer_stride,
      .dst_row_stride = dst->row_stride,
      .src_x = sx,
      .src_y = sy,
      .dst_x = dx,
      .dst_y = dy,
      .width = w,
      .height = h,
      .dst_tile_shift = dst->tile_shift,
   };
   const uint32_t groups[3] = {DIV_ROUND_UP(x4 ? DIV_ROUND_UP(w, 4) : w, MALI_META_COPY_WG),
                               DIV_ROUND_UP(h, MALI_META_COPY_WG), layers};
   MALI_PER_ARCH(cmd_dispatch_meta)(cmd, s, &push, sizeof(push), groups,
                          (const uint32_t(*)[8])tex, 1);
}

static uint32_t
subresource_layers(const struct vk_image *img, const VkImageSubresourceLayers *sr,
                   const VkExtent3D *extent)
{
   if (img->image_type == VK_IMAGE_TYPE_3D)
      return extent->depth;
   return vk_image_subresource_layer_count(img, sr);
}

/* A copy into level 0 of an image with CRC state writes it behind the
 * CRCs' back (panvk copy_image_touches_crc): bump the seed once per copy
 * command. */
static bool
copy_touches_crc(const struct mali_image *img, const VkImageSubresourceLayers *sr)
{
   return img->crc_header && sr->mipLevel == 0 && (sr->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) &&
          !mali_crc_options.skip_copy_invalidate;
}

/*
 * On v9: copy this colour region with the fragment-side copy pass rather
 * than the compute copy, because the compute job would close the open
 * batch. Uncompressed 2D colour planes only (the pass renders the plane as
 * a uint format of its texel size); anything else stays compute.
 */
static bool
copy_on_fragment(struct mali_cmd_buffer *cmd, const struct mali_image *src,
                 const struct mali_image *dst, VkImageAspectFlags aspect,
                 const struct copy_surface *s)
{
#if PAN_ARCH < 9
   /* v7's copy pass writes its target through v7_copy_fmt, which only the
    * AFBC formats have (file comment): other planes take the compute
    * copy. */
   return false;
#elif PAN_ARCH < 10
   return aspect == VK_IMAGE_ASPECT_COLOR_BIT && src->vk.image_type == VK_IMAGE_TYPE_2D &&
          dst->vk.image_type == VK_IMAGE_TYPE_2D && s->block_w == 1 && s->block_h == 1 &&
          util_is_power_of_two_nonzero(s->block_bytes) && s->block_bytes <= 16 &&
          mali_jm_cmd_transfer_needs_frag(cmd);
#else
   return false;
#endif
}

#if PAN_ARCH < 9
static bool one_to_one_on_fragment(struct mali_cmd_buffer *cmd, const struct mali_image *src,
                                   const struct mali_image *dst);
static void blit_layers_v7(struct mali_cmd_buffer *cmd, const struct mali_image *src,
                           const struct mali_image *dst, const VkImageBlit2 *r, VkFilter filter,
                           uint32_t src_layer, uint32_t dst_layer, uint32_t layers);
#endif

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdCopyImage2)(VkCommandBuffer commandBuffer, const VkCopyImageInfo2 *info)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(mali_image, src, info->srcImage);
   VK_FROM_HANDLE(mali_image, dst, info->dstImage);

#if PAN_ARCH < 9
   dst->fresh = false;
#endif

   for (uint32_t i = 0; i < info->regionCount; i++) {
      if (copy_touches_crc(dst, &info->pRegions[i].dstSubresource)) {
         MALI_PER_ARCH(cmd_crc_invalidate)(cmd, dst);
         break;
      }
   }

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageCopy2 *r = &info->pRegions[i];
      u_foreach_bit(a, r->srcSubresource.aspectMask) {
         const VkImageAspectFlags aspect = BITFIELD_BIT(a);
         /* Multi-aspect copies pair the aspects in order. */
         const VkImageAspectFlags daspect =
            r->dstSubresource.aspectMask == r->srcSubresource.aspectMask ?
               aspect : r->dstSubresource.aspectMask;
         const bool src3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
         const bool dst3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;
         struct copy_surface s, d;
         image_surface(src, aspect, r->srcSubresource.mipLevel,
                       src3d ? r->srcOffset.z : r->srcSubresource.baseArrayLayer, &s);
         image_surface(dst, daspect, r->dstSubresource.mipLevel,
                       dst3d ? r->dstOffset.z : r->dstSubresource.baseArrayLayer, &d);
         const uint32_t layers = subresource_layers(&src->vk, &r->srcSubresource, &r->extent);
         /* The extent is in source texels; both sides count blocks of the
          * same size (size-compatible formats). */
         const int sx = r->srcOffset.x / s.block_w, sy = r->srcOffset.y / s.block_h;
         const int dx = r->dstOffset.x / d.block_w, dy = r->dstOffset.y / d.block_h;
         const uint32_t w = DIV_ROUND_UP(r->extent.width, s.block_w);
         const uint32_t h = DIV_ROUND_UP(r->extent.height, s.block_h);
         const unsigned splane = aspect_plane(src, aspect);
         const unsigned dplane = aspect_plane(dst, daspect);
         if (unlikely(src->vk.samples > 1)) {
            /* Multisampled images (never AFBC; both have the same samples):
             * every sample is a surface of the level, the layout's surface
             * stride apart, copied as the compute copy copies a layer. */
            const uint64_t sstride =
               src->planes[splane].layout.slices[r->srcSubresource.mipLevel].surface_stride;
            const uint64_t dstride =
               dst->planes[dplane].layout.slices[r->dstSubresource.mipLevel].surface_stride;
            for (unsigned smp = 0; smp < src->vk.samples; smp++) {
               struct copy_surface ss = s, ds = d;
               ss.base += smp * sstride;
               ds.base += smp * dstride;
               dispatch_copy(cmd, &ss, sx, sy, &ds, dx, dy, w, h, layers);
            }
            continue;
         }
#if PAN_ARCH < 9
         /* An image copy between identical formats is an unscaled blit:
          * on the fragment side when the compute copy would wait for
          * fragment work there (one_to_one_on_fragment). */
         if (src->vk.format == dst->vk.format && aspect == daspect && !src3d && !dst3d &&
             s.block_w == 1 && s.block_h == 1 && !mali_image_is_afbc(src) &&
             !mali_image_is_afbc(dst) && one_to_one_on_fragment(cmd, src, dst)) {
            const VkImageBlit2 br = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
               .srcSubresource = {aspect, r->srcSubresource.mipLevel,
                                  r->srcSubresource.baseArrayLayer, layers},
               .srcOffsets = {{r->srcOffset.x, r->srcOffset.y, 0},
                              {r->srcOffset.x + (int32_t)r->extent.width,
                               r->srcOffset.y + (int32_t)r->extent.height, 1}},
               .dstSubresource = {aspect, r->dstSubresource.mipLevel,
                                  r->dstSubresource.baseArrayLayer, layers},
               .dstOffsets = {{r->dstOffset.x, r->dstOffset.y, 0},
                              {r->dstOffset.x + (int32_t)r->extent.width,
                               r->dstOffset.y + (int32_t)r->extent.height, 1}},
            };
            blit_layers_v7(cmd, src, dst, &br, VK_FILTER_NEAREST,
                           r->srcSubresource.baseArrayLayer, r->dstSubresource.baseArrayLayer,
                           layers);
            continue;
         }
#endif
         if (mali_image_is_afbc(dst) || copy_on_fragment(cmd, src, dst, aspect, &s)) {
            const struct copy_src cs = {
               .img = mali_image_is_afbc(src) ? src : NULL,
               .plane = splane,
               .level = r->srcSubresource.mipLevel,
               .layer = r->srcSubresource.baseArrayLayer,
               .raw = s,
               .x = sx,
               .y = sy,
            };
            copy_to_afbc(cmd, dst, dplane, r->dstSubresource.mipLevel,
                         r->dstSubresource.baseArrayLayer, dx, dy, w, h, layers, &cs);
         } else if (mali_image_is_afbc(src)) {
            copy_from_texture(cmd, src, splane, r->srcSubresource.mipLevel,
                              r->srcSubresource.baseArrayLayer, sx, sy, &d, dx, dy, w, h,
                              layers);
         } else {
            dispatch_copy(cmd, &s, sx, sy, &d, dx, dy, w, h, layers);
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdCopyBufferToImage2)(VkCommandBuffer commandBuffer, const VkCopyBufferToImageInfo2 *info)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_buffer, buf, info->srcBuffer);
   VK_FROM_HANDLE(mali_image, img, info->dstImage);

   for (uint32_t i = 0; i < info->regionCount; i++) {
      if (copy_touches_crc(img, &info->pRegions[i].imageSubresource)) {
         MALI_PER_ARCH(cmd_crc_invalidate)(cmd, img);
         break;
      }
   }

#if PAN_ARCH < 9
   /* The first write of a fresh image (mali_image::fresh): its copy jobs
    * skip the image-only barriers' requirements, which are about other
    * images (mali_jm_cmd_buffer.c vtc_chain). hakuX gives every texture
    * it redefines a new image of its own memory; the copy then no longer
    * waits for all the fragment work before it. */
   cmd->jm.xfer_fresh = img->fresh && !mali_image_is_afbc(img);
   img->fresh = false;
#endif

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkBufferImageCopy2 *r = &info->pRegions[i];
      const bool is3d = img->vk.image_type == VK_IMAGE_TYPE_3D;
      struct copy_surface d, s;
      image_surface(img, r->imageSubresource.aspectMask, r->imageSubresource.mipLevel,
                    is3d ? r->imageOffset.z : r->imageSubresource.baseArrayLayer, &d);
      buffer_surface(buf, r, &d, &s);
      const int dx = r->imageOffset.x / d.block_w, dy = r->imageOffset.y / d.block_h;
      const uint32_t w = DIV_ROUND_UP(r->imageExtent.width, d.block_w);
      const uint32_t h = DIV_ROUND_UP(r->imageExtent.height, d.block_h);
      const uint32_t layers = subresource_layers(&img->vk, &r->imageSubresource, &r->imageExtent);
#if PAN_ARCH < 9
      if (copy_to_image_frag(cmd, img, r->imageSubresource.mipLevel, &s, &d, dx, dy, w, h,
                             layers))
         continue;
#endif
      if (mali_image_is_afbc(img)) {
         const struct copy_src cs = {.raw = s, .x = 0, .y = 0};
         copy_to_afbc(cmd, img, aspect_plane(img, r->imageSubresource.aspectMask),
                      r->imageSubresource.mipLevel, r->imageSubresource.baseArrayLayer, dx,
                      dy, w, h, layers, &cs);
      } else {
         dispatch_copy(cmd, &s, 0, 0, &d, dx, dy, w, h, layers);
      }
   }
#if PAN_ARCH < 9
   cmd->jm.xfer_fresh = false;
#endif
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdCopyImageToBuffer2)(VkCommandBuffer commandBuffer, const VkCopyImageToBufferInfo2 *info)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(mali_image, img, info->srcImage);
   VK_FROM_HANDLE(vk_buffer, buf, info->dstBuffer);

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkBufferImageCopy2 *r = &info->pRegions[i];
      const bool is3d = img->vk.image_type == VK_IMAGE_TYPE_3D;
      struct copy_surface s, d;
      image_surface(img, r->imageSubresource.aspectMask, r->imageSubresource.mipLevel,
                    is3d ? r->imageOffset.z : r->imageSubresource.baseArrayLayer, &s);
      buffer_surface(buf, r, &s, &d);
      const int sx = r->imageOffset.x / s.block_w, sy = r->imageOffset.y / s.block_h;
      const uint32_t w = DIV_ROUND_UP(r->imageExtent.width, s.block_w);
      const uint32_t h = DIV_ROUND_UP(r->imageExtent.height, s.block_h);
      const uint32_t layers = subresource_layers(&img->vk, &r->imageSubresource, &r->imageExtent);
#if PAN_ARCH < 9
      /* The buffer memory written, up to the end of the last row, for the
       * v7 indexed draws (mali_v7_note_buffer_write). */
      if (w && h && layers)
         mali_v7_note_buffer_write(cmd, d.base,
                                   (uint64_t)(layers - 1) * d.layer_stride +
                                      (uint64_t)(h - 1) * d.row_stride +
                                      (uint64_t)w * d.block_bytes);
#endif
#if PAN_ARCH < 9
      if (copy_to_buffer_rt(cmd, img, aspect_plane(img, r->imageSubresource.aspectMask),
                            r->imageSubresource.mipLevel, r->imageSubresource.baseArrayLayer, sx,
                            sy, &s, &d, w, h, layers))
         continue;
      if (copy_to_buffer_frag(cmd, img, aspect_plane(img, r->imageSubresource.aspectMask),
                              r->imageSubresource.mipLevel, r->imageSubresource.baseArrayLayer,
                              sx, sy, &s, &d, w, h, layers))
         continue;
#endif
      bool sample_src = mali_image_is_afbc(img);
#if PAN_ARCH >= 9
      /* The compute shader fetches four R32_UINT texels per invocation.
       * Keep the raw copy for other layouts, aspects and element sizes. */
      sample_src |= img->vk.image_type == VK_IMAGE_TYPE_2D && layers == 1 &&
                    r->imageSubresource.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
                    s.tile_shift == 4 && s.block_bytes == 4 &&
                    !(d.base & 63) && !(d.row_stride & 63);
#endif
      if (sample_src)
         copy_from_texture(cmd, img, aspect_plane(img, r->imageSubresource.aspectMask),
                           r->imageSubresource.mipLevel, r->imageSubresource.baseArrayLayer,
                           sx, sy, &d, 0, 0, w, h, layers);
      else
         dispatch_copy(cmd, &s, sx, sy, &d, 0, 0, w, h, layers);
   }
}

/* ---------------------------------------------------------------------- */
/* Clears                                                                  */

static uint32_t
level_layers(const struct mali_image *img, const VkImageSubresourceRange *range,
             unsigned level)
{
   if (img->vk.image_type == VK_IMAGE_TYPE_3D)
      return u_minify(img->vk.extent.depth, level);
   return vk_image_subresource_layer_count(&img->vk, range);
}

static void
clear_pass(struct mali_cmd_buffer *cmd, struct mali_render_desc *d, const struct mali_image *img,
           unsigned level)
{
   d->width = u_minify(img->vk.extent.width, level);
   d->height = u_minify(img->vk.extent.height, level);
   d->area = (VkRect2D){{0, 0}, {d->width, d->height}};
   transfer_pass(cmd, d);
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdClearColorImage)(VkCommandBuffer commandBuffer, VkImage image,
                                  VkImageLayout imageLayout, const VkClearColorValue *pColor,
                                  uint32_t rangeCount, const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(mali_image, img, image);
#if PAN_ARCH < 9
   img->fresh = false;
#endif
   const enum pipe_format format = img->planes[0].format;

   if (cmd->gfx.render.active)
      return;
   for (uint32_t i = 0; i < rangeCount; i++) {
      const VkImageSubresourceRange *r = &pRanges[i];
      const uint32_t levels = vk_image_subresource_level_count(&img->vk, r);
      for (uint32_t l = 0; l < levels; l++) {
         const unsigned level = r->baseMipLevel + l;
         struct mali_render_desc d = {
            .layer_count = level_layers(img, r, level),
            .rt_count = 1,
         };
         d.rt[0] = (struct mali_fb_target){
            .image = img,
            .plane = 0,
            .level = level,
            .layer = img->vk.image_type == VK_IMAGE_TYPE_3D ? 0 : r->baseArrayLayer,
            .format = format,
            .load = MALI_ATT_LOAD_CLEAR,
            .store = true,
         };
         d.clear_color[0] = *pColor;
         clear_pass(cmd, &d, img, level);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdClearDepthStencilImage)(VkCommandBuffer commandBuffer, VkImage image,
                                         VkImageLayout imageLayout,
                                         const VkClearDepthStencilValue *pDepthStencil,
                                         uint32_t rangeCount, const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(mali_image, img, image);
#if PAN_ARCH < 9
   img->fresh = false;
#endif

   if (cmd->gfx.render.active)
      return;
   for (uint32_t i = 0; i < rangeCount; i++) {
      const VkImageSubresourceRange *r = &pRanges[i];
      const uint32_t levels = vk_image_subresource_level_count(&img->vk, r);
      for (uint32_t l = 0; l < levels; l++) {
         const unsigned level = r->baseMipLevel + l;
         struct mali_render_desc d = {
            .layer_count = level_layers(img, r, level),
            .clear_depth = pDepthStencil->depth,
            .clear_stencil = pDepthStencil->stencil,
         };
         const struct mali_fb_target base = {
            .image = img,
            .level = level,
            .layer = r->baseArrayLayer,
            .load = MALI_ATT_LOAD_CLEAR,
            .store = true,
         };
         if ((r->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) && vk_format_has_depth(img->vk.format)) {
            d.z = base;
            d.z.plane = aspect_plane(img, VK_IMAGE_ASPECT_DEPTH_BIT);
            d.z.format = img->planes[d.z.plane].format;
         }
         if ((r->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) &&
             vk_format_has_stencil(img->vk.format)) {
            d.s = base;
            d.s.plane = aspect_plane(img, VK_IMAGE_ASPECT_STENCIL_BIT);
            d.s.format = img->planes[d.s.plane].format;
         }
         clear_pass(cmd, &d, img, level);
      }
   }
}

/* ---------------------------------------------------------------------- */
/* Blits                                                                   */

static enum mali_meta_fs_type
fs_type(enum pipe_format f)
{
   if (util_format_is_pure_uint(f))
      return MALI_META_FS_UINT;
   if (util_format_is_pure_sint(f))
      return MALI_META_FS_SINT;
   return MALI_META_FS_FLOAT;
}

/* dst pixel centre d maps to source texel coordinate
 * s0 + (d - d0) * (s1 - s0) / (d1 - d0); normalized by the source size. */
static void
blit_axis(int32_t s0, int32_t s1, int32_t d0, int32_t d1, uint32_t size, float *scale,
          float *offset)
{
   const float k = (float)(s1 - s0) / (float)(d1 - d0);
   *scale = k / (float)size;
   *offset = ((float)s0 - (float)d0 * k) / (float)size;
}

#if PAN_ARCH < 9
/*
 * An unscaled copy between identical formats that the compute copy would
 * do on the vtc chain while it has to wait for fragment work (the open
 * batch's, or a render target's that an earlier pass drew: Vita3K's
 * surface copies right after the pass that drew the source). Every later
 * vtc atom would wait behind it in the slot order, so no later pass could
 * tile while the earlier ones shade. The blit pass does it on the
 * fragment slot instead, behind the rendering it reads (as
 * copy_to_buffer_frag). The pass draws into the destination and samples
 * the source, so their format must be renderable and sampleable; the
 * images' usage flags do not matter (neither is AFBC here, and a plain
 * plane renders and samples whatever it was created for: Vita3K's surface
 * sync blits a render target into a TRANSFER_SRC | TRANSFER_DST image).
 */
static bool
one_to_one_on_fragment(struct mali_cmd_buffer *cmd, const struct mali_image *src,
                       const struct mali_image *dst)
{
   /* Linear planes keep the compute copy: a render target's row stride has
    * alignment rules a linear image need not meet. */
   if (dst->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR ||
       src->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR)
      return false;
   const VkFormatFeatureFlags feat =
      mali_format_image_features(mali_device_physical(cmd->dev), dst->vk.format);
   if (!(feat & (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
                 VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) ||
       !(feat & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
      return false;
   const VkImageUsageFlags rt =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   return (src->vk.usage & rt) || mali_jm_cmd_transfer_waits_frag(cmd);
}

/*
 * Layers [src_layer, src_layer + layers) of `src` into as many from
 * dst_layer of `dst` (Z slices on a 3D side) for one region of
 * vkCmdBlitImage2 on v7: the blit pass of CmdBlitImage2 below, plus depth
 * and stencil (MALI_META_FS_BLIT as z_op / s_op, the destination's planes
 * as the pass's depth and stencil targets; Vulkan allows these only
 * between identical formats, with NEAREST). An unscaled, unflipped region
 * between identical formats with no compressed or AFBC image and texels of
 * 1, 2, 4, 8 or 16 bytes is a raw copy of each aspect's plane on the
 * compute copy instead (dispatch_copy, which copies no other block size),
 * unless one_to_one_on_fragment says it belongs on the fragment side.
 */
static void
blit_layers_v7(struct mali_cmd_buffer *cmd, const struct mali_image *src,
               const struct mali_image *dst, const VkImageBlit2 *r, VkFilter filter,
               uint32_t src_layer, uint32_t dst_layer, uint32_t layers)
{
   const VkImageAspectFlags aspects = r->dstSubresource.aspectMask &
                                      (VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT |
                                       VK_IMAGE_ASPECT_STENCIL_BIT);
   if (!aspects)
      return;
   const bool color = aspects & VK_IMAGE_ASPECT_COLOR_BIT;
   const bool depth = (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) && vk_format_has_depth(dst->vk.format);
   const bool stencil =
      (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) && vk_format_has_stencil(dst->vk.format);
   const unsigned slevel = r->srcSubresource.mipLevel;
   const unsigned dlevel = r->dstSubresource.mipLevel;

   const int32_t dx0 = MIN2(r->dstOffsets[0].x, r->dstOffsets[1].x);
   const int32_t dx1 = MAX2(r->dstOffsets[0].x, r->dstOffsets[1].x);
   const int32_t dy0 = MIN2(r->dstOffsets[0].y, r->dstOffsets[1].y);
   const int32_t dy1 = MAX2(r->dstOffsets[0].y, r->dstOffsets[1].y);
   if (dx1 <= dx0 || dy1 <= dy0)
      return;

   const bool src3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
   const bool dst3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;
   const int32_t sx0 = r->srcOffsets[0].x, sx1 = r->srcOffsets[1].x;
   const int32_t sy0 = r->srcOffsets[0].y, sy1 = r->srcOffsets[1].y;
   const enum pipe_format sfmt = src->planes[0].format;
   /* Plane 0 decides: a second plane is only ever S8 (mali_format_planes). */
   const unsigned sbytes = util_format_get_blocksize(sfmt);
   const bool one_to_one =
      src->vk.format == dst->vk.format && sx1 > sx0 && sy1 > sy0 &&
      r->dstOffsets[1].x > r->dstOffsets[0].x && r->dstOffsets[1].y > r->dstOffsets[0].y &&
      sx1 - sx0 == dx1 - dx0 && sy1 - sy0 == dy1 - dy0 &&
      util_format_get_blockwidth(sfmt) == 1 && util_format_get_blockheight(sfmt) == 1 &&
      util_is_power_of_two_nonzero(sbytes) && sbytes <= 16 &&
      !mali_image_is_afbc(src) && !mali_image_is_afbc(dst) &&
      (src3d || dst3d || vk_image_subresource_layer_count(&src->vk, &r->srcSubresource) == layers);
   if (one_to_one && one_to_one_on_fragment(cmd, src, dst)) {
      /* The blit pass at texel centres, nearest: the same texels. */
      filter = VK_FILTER_NEAREST;
   } else if (one_to_one) {
      u_foreach_bit(a, aspects) {
         const VkImageAspectFlags aspect = BITFIELD_BIT(a);
         if ((aspect == VK_IMAGE_ASPECT_DEPTH_BIT && !depth) ||
             (aspect == VK_IMAGE_ASPECT_STENCIL_BIT && !stencil))
            continue;
         struct copy_surface s, d;
         image_surface(src, aspect, slevel, src_layer, &s);
         image_surface(dst, aspect, dlevel, dst_layer, &d);
         dispatch_copy(cmd, &s, sx0, sy0, &d, dx0, dy0, (uint32_t)(dx1 - dx0),
                       (uint32_t)(dy1 - dy0), layers);
      }
      return;
   }

   struct mali_meta_fs_key key = {
      .layered = layers > 1,
   };
   struct mali_meta_fs_push push = {
      .area = {dx0, dy0, dx1 - 1, dy1 - 1},
   };
   blit_axis(r->srcOffsets[0].x, r->srcOffsets[1].x, r->dstOffsets[0].x, r->dstOffsets[1].x,
             u_minify(src->vk.extent.width, slevel), &push.blit_scale[0], &push.blit_offset[0]);
   blit_axis(r->srcOffsets[0].y, r->srcOffsets[1].y, r->dstOffsets[0].y, r->dstOffsets[1].y,
             u_minify(src->vk.extent.height, slevel), &push.blit_scale[1], &push.blit_offset[1]);

   struct mali_render_desc d = {
      .width = u_minify(dst->vk.extent.width, dlevel),
      .height = u_minify(dst->vk.extent.height, dlevel),
      .area = {{dx0, dy0}, {(uint32_t)(dx1 - dx0), (uint32_t)(dy1 - dy0)}},
      .layer_count = layers,
   };
   const struct mali_fb_target base = {
      .image = dst,
      .level = dlevel,
      .layer = dst_layer,
      .load = MALI_ATT_LOAD_DONT_CARE,
      .store = true,
      .always_write = true,
   };

   /* Textures in the shader's order: colour source and target, then depth
    * source and target, then stencil's. */
   uint32_t tex[6][8];
   unsigned ntex = 0;
   bool ok = true;
   if (color) {
      const enum pipe_format dfmt = dst->planes[0].format;
      key.rt_op[0] = MALI_META_FS_BLIT;
      key.rt_type[0] = fs_type(dfmt);
      ok = ok && MALI_PER_ARCH(cmd_pack_plane_texture)(cmd, src, 0, sfmt, slevel, src_layer,
                                                       layers, tex[ntex++]);
      ok = ok && MALI_PER_ARCH(cmd_pack_plane_texture)(cmd, dst, 0, dfmt, dlevel, dst_layer,
                                                       layers, tex[ntex++]);
      d.rt_count = 1;
      d.rt[0] = base;
      d.rt[0].plane = 0;
      d.rt[0].format = dfmt;
   }
   const VkImageAspectFlags zs[2] = {depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0,
                                     stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0};
   for (unsigned k = 0; k < 2; k++) {
      if (!zs[k])
         continue;
      const unsigned splane = aspect_plane(src, zs[k]);
      const unsigned dplane = aspect_plane(dst, zs[k]);
      ok = ok && MALI_PER_ARCH(cmd_pack_plane_texture)(cmd, src, splane,
                                                       src->planes[splane].format, slevel,
                                                       src_layer, layers, tex[ntex++]);
      ok = ok && MALI_PER_ARCH(cmd_pack_plane_texture)(cmd, dst, dplane,
                                                       dst->planes[dplane].format, dlevel,
                                                       dst_layer, layers, tex[ntex++]);
      struct mali_fb_target *t = k ? &d.s : &d.z;
      *t = base;
      t->plane = dplane;
      t->format = dst->planes[dplane].format;
      if (k)
         key.s_op = MALI_META_FS_BLIT;
      else
         key.z_op = MALI_META_FS_BLIT;
   }
   if (!ok) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   if (!ntex)
      return;

   /* Depth and stencil blits are nearest by Vulkan's rules; colour takes
    * the command's filter. */
   const bool nearest = filter == VK_FILTER_NEAREST || !color;
   uint32_t sampler[8];
   pan_cast_and_pack(sampler, SAMPLER, cfg) {
      cfg.seamless_cube_map = false;
      cfg.normalized_coordinates = true;
      cfg.minify_nearest = nearest;
      cfg.magnify_nearest = nearest;
      cfg.clamp_integer_array_indices = true;
   }

   const struct mali_render_blit blit = {
      .key = &key,
      .push = &push,
      .textures = (const uint32_t(*)[8])tex,
      .texture_count = ntex,
      .sampler = sampler,
   };
   d.blit = &blit;
   transfer_pass(cmd, &d);
}

/*
 * One region of vkCmdBlitImage2 on v7. A 2D side's Z range is 0..1 and
 * its layers start at baseArrayLayer. With a 3D side, a region that maps
 * the slices one to one in order is one pass over them as layers; any
 * other region takes one pass per destination slice, from the source slice
 * under that slice's centre. The blit pass samples one slice per layer, so
 * Z is not filtered: a LINEAR blit that scales Z reads the nearest source
 * slice.
 */
static void
blit_region_v7(struct mali_cmd_buffer *cmd, const struct mali_image *src,
               const struct mali_image *dst, const VkImageBlit2 *r, VkFilter filter)
{
   const uint32_t src_base = r->srcSubresource.baseArrayLayer;
   const uint32_t dst_base = r->dstSubresource.baseArrayLayer;
   const bool src3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
   const bool dst3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;
   if (!src3d && !dst3d) {
      blit_layers_v7(cmd, src, dst, r, filter, src_base, dst_base,
                     vk_image_subresource_layer_count(&dst->vk, &r->dstSubresource));
      return;
   }

   const int32_t sz0 = r->srcOffsets[0].z, sz1 = r->srcOffsets[1].z;
   const int32_t dz0 = r->dstOffsets[0].z, dz1 = r->dstOffsets[1].z;
   const int32_t smin = MIN2(sz0, sz1), smax = MAX2(sz0, sz1);
   const int32_t dmin = MIN2(dz0, dz1), dmax = MAX2(dz0, dz1);
   if (smax <= smin || dmax <= dmin)
      return;
   if (sz1 - sz0 == dz1 - dz0 || (smax - smin == 1 && dmax - dmin == 1)) {
      blit_layers_v7(cmd, src, dst, r, filter, src3d ? (uint32_t)smin : src_base,
                     dst3d ? (uint32_t)dmin : dst_base, (uint32_t)(dmax - dmin));
      return;
   }
   for (int32_t z = dmin; z < dmax; z++) {
      /* The slice's centre z + 0.5 maps to source Z sz0 + num / den
       * (blit_axis's mapping, doubled to keep it in integers). */
      const int32_t num = (2 * (z - dz0) + 1) * (sz1 - sz0), den = 2 * (dz1 - dz0);
      const int32_t s = CLAMP(sz0 + (int32_t)floor((double)num / den), smin, smax - 1);
      blit_layers_v7(cmd, src, dst, r, filter, src3d ? (uint32_t)s : src_base,
                     dst3d ? (uint32_t)z : dst_base, 1);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
   }
}
#endif /* PAN_ARCH < 9 */

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdBlitImage2)(VkCommandBuffer commandBuffer, const VkBlitImageInfo2 *info)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(mali_image, src, info->srcImage);
   VK_FROM_HANDLE(mali_image, dst, info->dstImage);
#if PAN_ARCH < 9
   dst->fresh = false;
#endif

   if (cmd->gfx.render.active)
      return;

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageBlit2 *r = &info->pRegions[i];
#if PAN_ARCH < 9
      blit_region_v7(cmd, src, dst, r, info->filter);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
#else
      if (!(r->dstSubresource.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT)) {
         vk_logw(VK_LOG_OBJS(cmd), "malisx2: depth/stencil blits are not supported");
         continue;
      }
      const unsigned slevel = r->srcSubresource.mipLevel;
      const unsigned dlevel = r->dstSubresource.mipLevel;
      const uint32_t layers = vk_image_subresource_layer_count(&dst->vk, &r->dstSubresource);
      const enum pipe_format sfmt = src->planes[0].format;
      const enum pipe_format dfmt = dst->planes[0].format;

      const int32_t dx0 = MIN2(r->dstOffsets[0].x, r->dstOffsets[1].x);
      const int32_t dx1 = MAX2(r->dstOffsets[0].x, r->dstOffsets[1].x);
      const int32_t dy0 = MIN2(r->dstOffsets[0].y, r->dstOffsets[1].y);
      const int32_t dy1 = MAX2(r->dstOffsets[0].y, r->dstOffsets[1].y);
      if (dx1 <= dx0 || dy1 <= dy0)
         continue;

      struct mali_meta_fs_key key = {
         .layered = layers > 1,
      };
      key.rt_op[0] = MALI_META_FS_BLIT;
      key.rt_type[0] = fs_type(dfmt);

      struct mali_meta_fs_push push = {
         .area = {dx0, dy0, dx1 - 1, dy1 - 1},
      };
      blit_axis(r->srcOffsets[0].x, r->srcOffsets[1].x, r->dstOffsets[0].x,
                r->dstOffsets[1].x, u_minify(src->vk.extent.width, slevel),
                &push.blit_scale[0], &push.blit_offset[0]);
      blit_axis(r->srcOffsets[0].y, r->srcOffsets[1].y, r->dstOffsets[0].y,
                r->dstOffsets[1].y, u_minify(src->vk.extent.height, slevel),
                &push.blit_scale[1], &push.blit_offset[1]);

      uint32_t tex[2][8];
      if (!MALI_PER_ARCH(cmd_pack_plane_texture)(cmd, src, 0, sfmt, slevel,
                                                 r->srcSubresource.baseArrayLayer, layers,
                                                 tex[0]) ||
          !MALI_PER_ARCH(cmd_pack_plane_texture)(cmd, dst, 0, dfmt, dlevel,
                                                 r->dstSubresource.baseArrayLayer, layers,
                                                 tex[1])) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      uint32_t sampler[8];
      const bool nearest = info->filter == VK_FILTER_NEAREST;
      pan_cast_and_pack(sampler, SAMPLER, cfg) {
         cfg.seamless_cube_map = false;
         cfg.normalized_coordinates = true;
         cfg.minify_nearest = nearest;
         cfg.magnify_nearest = nearest;
         cfg.clamp_integer_array_indices = true;
      }

      const struct mali_render_blit blit = {
         .key = &key,
         .push = &push,
         .textures = (const uint32_t(*)[8])tex,
         .texture_count = 2,
         .sampler = sampler,
      };
      struct mali_render_desc d = {
         .width = u_minify(dst->vk.extent.width, dlevel),
         .height = u_minify(dst->vk.extent.height, dlevel),
         .area = {{dx0, dy0}, {(uint32_t)(dx1 - dx0), (uint32_t)(dy1 - dy0)}},
         .layer_count = layers,
         .rt_count = 1,
         .blit = &blit,
      };
      d.rt[0] = (struct mali_fb_target){
         .image = dst,
         .plane = 0,
         .level = dlevel,
         .layer = r->dstSubresource.baseArrayLayer,
         .format = dfmt,
         .load = MALI_ATT_LOAD_DONT_CARE,
         .store = true,
         .always_write = true,
      };
      transfer_pass(cmd, &d);
#endif
   }
}

/* ---------------------------------------------------------------------- */
/* Resolves                                                                */

/*
 * One resolve pass: a render pass on dst whose frame shader (the blit
 * pass's, MALI_META_FS_RESOLVE) writes the resolved samples of src inside
 * `area` and keeps dst's own pixels outside it, on every tile. Colour,
 * depth and stencil each get a pass of their own: they are separate planes
 * here, so a pass never has to keep the other aspect.
 */
void
MALI_PER_ARCH(cmd_resolve_pass)(struct mali_cmd_buffer *cmd, VkImageAspectFlagBits aspect,
                                const struct mali_fb_resolve *src,
                                const struct mali_fb_resolve *dst, const VkRect2D *area,
                                int32_t dx, int32_t dy, uint32_t layers)
{
   const uint32_t w = u_minify(dst->image->vk.extent.width, dst->level);
   const uint32_t h = u_minify(dst->image->vk.extent.height, dst->level);
   const int32_t x0 = MAX2(area->offset.x, 0), y0 = MAX2(area->offset.y, 0);
   const int32_t x1 = MIN2(area->offset.x + (int32_t)area->extent.width, (int32_t)w);
   const int32_t y1 = MIN2(area->offset.y + (int32_t)area->extent.height, (int32_t)h);
   if (x1 <= x0 || y1 <= y0 || !layers)
      return;

   struct mali_meta_fs_key key = {
      .layered = layers > 1,
      .ms_log2 = util_logbase2(src->image->vk.samples),
   };
   struct mali_render_desc d = {
      .width = w,
      .height = h,
      .area = {{x0, y0}, {(uint32_t)(x1 - x0), (uint32_t)(y1 - y0)}},
      .layer_count = layers,
   };
   const struct mali_fb_target t = {
      .image = dst->image,
      .plane = dst->plane,
      .level = dst->level,
      .layer = dst->layer,
      .format = dst->format,
      .load = MALI_ATT_LOAD_DONT_CARE,
      .store = true,
      .always_write = true,
   };
   switch (aspect) {
   case VK_IMAGE_ASPECT_DEPTH_BIT:
      key.z_op = MALI_META_FS_RESOLVE;
      key.z_mode = dst->mode;
      d.z = t;
      break;
   case VK_IMAGE_ASPECT_STENCIL_BIT:
      key.s_op = MALI_META_FS_RESOLVE;
      key.s_mode = dst->mode;
      d.s = t;
      break;
   default:
      key.rt_op[0] = MALI_META_FS_RESOLVE;
      key.rt_type[0] = fs_type(dst->format);
      d.rt_count = 1;
      d.rt[0] = t;
      break;
   }

   const struct mali_meta_fs_push push = {
      .area = {x0, y0, x1 - 1, y1 - 1},
      .copy_delta = {dx, dy},
   };
   uint32_t tex[2][8];
   if (!MALI_PER_ARCH(cmd_pack_plane_texture)(cmd, src->image, src->plane, src->format,
                                              src->level, src->layer, layers, tex[0]) ||
       !MALI_PER_ARCH(cmd_pack_plane_texture)(cmd, dst->image, dst->plane, dst->format,
                                              dst->level, dst->layer, layers, tex[1])) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   const struct mali_render_blit blit = {
      .key = &key,
      .push = &push,
      .textures = (const uint32_t(*)[8])tex,
      .texture_count = 2,
   };
   d.blit = &blit;
   transfer_pass(cmd, &d);
}

/* vkCmdResolveImage2: colour, each region one resolve pass. */
VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdResolveImage2)(VkCommandBuffer commandBuffer, const VkResolveImageInfo2 *info)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(mali_image, src, info->srcImage);
   VK_FROM_HANDLE(mali_image, dst, info->dstImage);
#if PAN_ARCH < 9
   dst->fresh = false;
#endif

   if (cmd->gfx.render.active)
      return;
   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageResolve2 *r = &info->pRegions[i];
      const struct mali_fb_resolve s = {
         .image = src,
         .level = r->srcSubresource.mipLevel,
         .layer = r->srcSubresource.baseArrayLayer,
         .format = src->planes[0].format,
      };
      const struct mali_fb_resolve d = {
         .image = dst,
         .level = r->dstSubresource.mipLevel,
         .layer = r->dstSubresource.baseArrayLayer,
         .format = dst->planes[0].format,
      };
      const VkRect2D area = {{r->dstOffset.x, r->dstOffset.y},
                             {r->extent.width, r->extent.height}};
      MALI_PER_ARCH(cmd_resolve_pass)(cmd, VK_IMAGE_ASPECT_COLOR_BIT, &s, &d, &area,
                                      r->srcOffset.x - r->dstOffset.x,
                                      r->srcOffset.y - r->dstOffset.y,
                                      vk_image_subresource_layer_count(&dst->vk,
                                                                       &r->dstSubresource));
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
   }
}
