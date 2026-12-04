/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * VK_EXT_host_image_copy: copies between host memory and images, and
 * between images, done by the CPU through the image memory's mapping
 * (after panvk_host_copy.c). Every image memory type is host-visible
 * (mali_GetImageMemoryRequirements2), and an image with HOST_TRANSFER
 * usage is never AFBC and has no CRC table (mali_image.c), so its planes
 * are linear or 16x16 u-interleaved, which Mesa's pan_tiling converts.
 * Depth and stencil live in planes of their own (mali_image.h), so an
 * aspect is always one plane with the memory's own texel size.
 *
 * Image layouts are not tracked (layout transitions change nothing in
 * memory), so vkTransitionImageLayout has nothing to do.
 */

#include "mali_vk.h"
#include "mali_image.h"
#include "mali_memory.h"

#include <stdlib.h>
#include <string.h>

#include "pan_tiling.h"
#include "util/format/u_format.h"
#include "vk_format.h"
#include "vk_image.h"
#include "vk_util.h"

/* The CPU view of a bound image's memory, from the image's start. */
static uint8_t *
image_cpu(struct mali_device *dev, const struct mali_image *img)
{
   struct mali_device_memory *mem = img->mem;
   if (!mem || mem->dmabuf_fd >= 0 || !mem->bo.cpu)
      return NULL;
   return (uint8_t *)mem->bo.cpu + img->mem_offset;
}

/* Cache maintenance of one level's layers of one plane, for a memory type
 * that is not host-coherent: flush after the CPU wrote, invalidate before
 * it reads. */
static void
sync_subres(struct mali_device *dev, const struct mali_image *img,
            const VkImageSubresourceLayers *sub, bool flush)
{
   struct mali_device_memory *mem = img->mem;
   if (mem->props & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
      return;
   u_foreach_bit(a, sub->aspectMask) {
      const struct mali_image_plane_layout *pl =
         &img->planes[mali_image_aspect_plane(img, 1u << a)].layout;
      const struct mali_image_slice *s = &pl->slices[sub->mipLevel];
      const uint32_t layers = vk_image_subresource_layer_count(&img->vk, sub);
      for (uint32_t l = 0; l < layers; l++) {
         const uint64_t off =
            img->mem_offset + s->offset + (uint64_t)(sub->baseArrayLayer + l) * pl->array_stride;
         if (flush)
            mali_kbase_bo_flush(dev->kbase, &mem->bo, off, s->size);
         else
            mali_kbase_bo_invalidate(dev->kbase, &mem->bo, off, s->size);
      }
   }
}

/* One aspect between host memory and the image (memory_to_image picks the
 * direction). */
static void
copy_aspect(const struct mali_image *img, uint8_t *img_cpu, VkImageAspectFlagBits aspect,
            uint32_t level, uint32_t base_layer, uint32_t layers, VkOffset3D offset,
            VkExtent3D extent, uint8_t *mem, const struct vk_image_buffer_layout *ml,
            VkHostImageCopyFlags flags, bool memory_to_image)
{
   const unsigned p = mali_image_aspect_plane(img, aspect);
   const struct mali_image_plane_layout *pl = &img->planes[p].layout;
   const struct mali_image_slice *s = &pl->slices[level];
   const enum pipe_format pfmt = img->planes[p].format;
   const struct util_format_description *fd = util_format_description(pfmt);
   const unsigned bw = fd->block.width, bh = fd->block.height;
   const unsigned bsize = fd->block.bits / 8;
   const bool linear = img->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR;
   assert(ml->element_size_B == bsize);

   for (uint32_t l = 0; l < layers; l++) {
      uint8_t *ilayer = img_cpu + s->offset + (uint64_t)(base_layer + l) * pl->array_stride;
      uint8_t *mlayer = mem + (uint64_t)l * ml->image_stride_B;

      if (flags & VK_HOST_IMAGE_COPY_MEMCPY_BIT) {
         /* The whole subresource as it lies in memory
          * (VkSubresourceHostMemcpySize is the slice's size). */
         if (memory_to_image)
            memcpy(ilayer, mlayer, s->size);
         else
            memcpy(mlayer, ilayer, s->size);
         continue;
      }

      for (uint32_t z = 0; z < extent.depth; z++) {
         uint8_t *idepth = ilayer + (uint64_t)(offset.z + z) * s->surface_stride;
         uint8_t *mdepth = mlayer + (uint64_t)z * ml->image_stride_B;
         if (linear) {
            const unsigned row_B = DIV_ROUND_UP(extent.width, bw) * bsize;
            for (uint32_t y = 0; y < extent.height; y += bh) {
               uint8_t *irow = idepth + (uint64_t)((offset.y + y) / bh) * s->row_stride +
                               (uint64_t)(offset.x / bw) * bsize;
               uint8_t *mrow = mdepth + (uint64_t)(y / bh) * ml->row_stride_B;
               if (memory_to_image)
                  memcpy(irow, mrow, row_B);
               else
                  memcpy(mrow, irow, row_B);
            }
         } else if (memory_to_image) {
            pan_store_tiled_image(idepth, mdepth, offset.x, offset.y, extent.width,
                                  extent.height, s->row_stride, ml->row_stride_B, pfmt,
                                  PAN_INTERLEAVE_NONE);
         } else {
            pan_load_tiled_image(mdepth, idepth, offset.x, offset.y, extent.width,
                                 extent.height, ml->row_stride_B, s->row_stride, pfmt,
                                 PAN_INTERLEAVE_NONE);
         }
      }
   }
}

/* A region's aspects in the order its memory holds them: depth then
 * stencil when both are copied (VkMemoryToImageCopy with both aspects is
 * not allowed, but stays well defined here). */
static void
copy_region(const struct mali_image *img, uint8_t *img_cpu, const VkImageSubresourceLayers *sub,
            VkOffset3D offset, VkExtent3D extent, uint8_t *mem,
            const struct vk_image_buffer_layout *ml, VkHostImageCopyFlags flags,
            bool memory_to_image)
{
   const uint32_t layers = vk_image_subresource_layer_count(&img->vk, sub);
   u_foreach_bit(a, sub->aspectMask) {
      copy_aspect(img, img_cpu, 1u << a, sub->mipLevel, sub->baseArrayLayer, layers, offset,
                  extent, mem, ml, flags, memory_to_image);
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_CopyMemoryToImage(VkDevice _device, const VkCopyMemoryToImageInfo *info)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   VK_FROM_HANDLE(mali_image, dst, info->dstImage);
   uint8_t *cpu = image_cpu(dev, dst);
   if (!cpu)
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED, "image memory has no CPU mapping");

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkMemoryToImageCopy *r = &info->pRegions[i];
      const struct vk_image_buffer_layout ml = vk_memory_to_image_copy_layout(&dst->vk, r);
      /* Partially written lines must not be overwritten by stale dirty
       * ones later: start from what the GPU wrote. */
      sync_subres(dev, dst, &r->imageSubresource, false);
      copy_region(dst, cpu, &r->imageSubresource, r->imageOffset, r->imageExtent,
                  (uint8_t *)r->pHostPointer, &ml, info->flags, true);
      sync_subres(dev, dst, &r->imageSubresource, true);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_CopyImageToMemory(VkDevice _device, const VkCopyImageToMemoryInfo *info)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   VK_FROM_HANDLE(mali_image, src, info->srcImage);
   uint8_t *cpu = image_cpu(dev, src);
   if (!cpu)
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED, "image memory has no CPU mapping");

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageToMemoryCopy *r = &info->pRegions[i];
      const struct vk_image_buffer_layout ml = vk_image_to_memory_copy_layout(&src->vk, r);
      sync_subres(dev, src, &r->imageSubresource, false);
      copy_region(src, cpu, &r->imageSubresource, r->imageOffset, r->imageExtent,
                  (uint8_t *)r->pHostPointer, &ml, info->flags, false);
   }
   return VK_SUCCESS;
}

/*
 * A tiled-to-tiled copy of a compressed format, through a linear strip of
 * one row of 4x4-block tiles at a time. Mesa's pan_copy_tiled_image takes a
 * whole-tile shortcut whenever the region is a multiple of 16 texels, with
 * tiles of 16x16 blocks: right for uncompressed formats, but a compressed
 * u-interleaved tile is 4x4 blocks, so the shortcut copies 16 times a tile
 * row and runs past the end of a small image (ASTC 8x8 and larger blocks on
 * a 240x240x4 3D image, CTS host_image_copy.simple).
 */
static void
copy_tiled_compressed(uint8_t *dst, const uint8_t *src, unsigned dst_x, unsigned dst_y,
                      unsigned src_x, unsigned src_y, unsigned w, unsigned h,
                      uint32_t dst_stride, uint32_t src_stride, enum pipe_format pfmt)
{
   const struct util_format_description *fd = util_format_description(pfmt);
   const unsigned bw = fd->block.width, bh = fd->block.height;
   const unsigned bsize = fd->block.bits / 8;
   const unsigned strip_h = 4 * bh; /* one tile row, in texels */
   const uint32_t row_B = DIV_ROUND_UP(w, bw) * bsize;
   uint8_t *strip = malloc((size_t)row_B * 4);
   if (!strip)
      return;
   for (unsigned y = 0; y < h; y += strip_h) {
      const unsigned sh = MIN2(strip_h, h - y);
      pan_load_tiled_image(strip, src, src_x, src_y + y, w, sh, row_B, src_stride, pfmt,
                           PAN_INTERLEAVE_NONE);
      pan_store_tiled_image(dst, strip, dst_x, dst_y + y, w, sh, dst_stride, row_B, pfmt,
                            PAN_INTERLEAVE_NONE);
   }
   free(strip);
}

/* One aspect of one region between two images. The formats have the same
 * texel block (size-compatible); samples are depth slices of the level
 * (surface_stride). */
static void
copy_image_aspect(const struct mali_image *dst, uint8_t *dst_cpu, unsigned dp,
                  const struct mali_image *src, uint8_t *src_cpu, unsigned sp,
                  const VkImageCopy2 *r, VkHostImageCopyFlags flags)
{
   const struct mali_image_plane_layout *dpl = &dst->planes[dp].layout;
   const struct mali_image_plane_layout *spl = &src->planes[sp].layout;
   const struct mali_image_slice *ds = &dpl->slices[r->dstSubresource.mipLevel];
   const struct mali_image_slice *ss = &spl->slices[r->srcSubresource.mipLevel];
   const enum pipe_format pfmt = src->planes[sp].format;
   const struct util_format_description *fd = util_format_description(pfmt);
   const unsigned bw = fd->block.width, bh = fd->block.height;
   const unsigned bsize = fd->block.bits / 8;
   const bool src_linear = src->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR;
   const bool dst_linear = dst->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR;

   /* 3D to 3D copies depth slices; a 2D array side copies layers (the
    * extent's depth is the layer count then, vk_image_subresource_layer_count
    * the other side's). */
   const uint32_t src_layers = vk_image_subresource_layer_count(&src->vk, &r->srcSubresource);
   const uint32_t dst_layers = vk_image_subresource_layer_count(&dst->vk, &r->dstSubresource);
   const bool src_3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
   const bool dst_3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;
   const uint32_t slices = src_3d ? r->extent.depth : src_layers;
   assert(slices == (dst_3d ? r->extent.depth : dst_layers));
   (void)dst_layers;
   const uint32_t samples = src->vk.samples;

   for (uint32_t z = 0; z < slices; z++) {
      const uint64_t s_off =
         ss->offset + (src_3d ? (uint64_t)(r->srcOffset.z + z) * ss->surface_stride
                              : (uint64_t)(r->srcSubresource.baseArrayLayer + z) * spl->array_stride);
      const uint64_t d_off =
         ds->offset + (dst_3d ? (uint64_t)(r->dstOffset.z + z) * ds->surface_stride
                              : (uint64_t)(r->dstSubresource.baseArrayLayer + z) * dpl->array_stride);

      if (flags & VK_HOST_IMAGE_COPY_MEMCPY_BIT) {
         /* Whole subresources: a level's size covers all its depth
          * slices and samples, so a 3D level is one copy. */
         assert(ss->size == ds->size);
         if (src_3d) {
            memcpy(dst_cpu + ds->offset, src_cpu + ss->offset, ss->size);
            break;
         }
         memcpy(dst_cpu + d_off, src_cpu + s_off, ss->size);
         continue;
      }

      for (uint32_t smp = 0; smp < samples; smp++) {
         uint8_t *sp_ = src_cpu + s_off + (uint64_t)smp * ss->surface_stride;
         uint8_t *dp_ = dst_cpu + d_off + (uint64_t)smp * ds->surface_stride;
         if (src_linear && dst_linear) {
            const unsigned row_B = DIV_ROUND_UP(r->extent.width, bw) * bsize;
            for (uint32_t y = 0; y < r->extent.height; y += bh) {
               memcpy(dp_ + (uint64_t)((r->dstOffset.y + y) / bh) * ds->row_stride +
                         (uint64_t)(r->dstOffset.x / bw) * bsize,
                      sp_ + (uint64_t)((r->srcOffset.y + y) / bh) * ss->row_stride +
                         (uint64_t)(r->srcOffset.x / bw) * bsize,
                      row_B);
            }
         } else if (src_linear) {
            pan_store_tiled_image(dp_,
                                  sp_ + (uint64_t)(r->srcOffset.y / bh) * ss->row_stride +
                                     (uint64_t)(r->srcOffset.x / bw) * bsize,
                                  r->dstOffset.x, r->dstOffset.y, r->extent.width,
                                  r->extent.height, ds->row_stride, ss->row_stride, pfmt,
                                  PAN_INTERLEAVE_NONE);
         } else if (dst_linear) {
            pan_load_tiled_image(dp_ + (uint64_t)(r->dstOffset.y / bh) * ds->row_stride +
                                    (uint64_t)(r->dstOffset.x / bw) * bsize,
                                 sp_, r->srcOffset.x, r->srcOffset.y, r->extent.width,
                                 r->extent.height, ds->row_stride, ss->row_stride, pfmt,
                                 PAN_INTERLEAVE_NONE);
         } else if (bw > 1 || bh > 1) {
            copy_tiled_compressed(dp_, sp_, r->dstOffset.x, r->dstOffset.y, r->srcOffset.x,
                                  r->srcOffset.y, r->extent.width, r->extent.height,
                                  ds->row_stride, ss->row_stride, pfmt);
         } else {
            pan_copy_tiled_image(dp_, sp_, r->dstOffset.x, r->dstOffset.y, r->srcOffset.x,
                                 r->srcOffset.y, r->extent.width, r->extent.height,
                                 ds->row_stride, ss->row_stride, pfmt);
         }
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_CopyImageToImage(VkDevice _device, const VkCopyImageToImageInfo *info)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   VK_FROM_HANDLE(mali_image, src, info->srcImage);
   VK_FROM_HANDLE(mali_image, dst, info->dstImage);
   uint8_t *src_cpu = image_cpu(dev, src);
   uint8_t *dst_cpu = image_cpu(dev, dst);
   if (!src_cpu || !dst_cpu)
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED, "image memory has no CPU mapping");

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageCopy2 *r = &info->pRegions[i];
      sync_subres(dev, src, &r->srcSubresource, false);
      sync_subres(dev, dst, &r->dstSubresource, false);
      /* Matching aspects pair up (depth with depth, stencil with stencil);
       * a single aspect each may differ (a color copy). */
      if (util_bitcount(r->srcSubresource.aspectMask) > 1) {
         u_foreach_bit(a, r->srcSubresource.aspectMask) {
            copy_image_aspect(dst, dst_cpu, mali_image_aspect_plane(dst, 1u << a), src, src_cpu,
                              mali_image_aspect_plane(src, 1u << a), r, info->flags);
         }
      } else {
         copy_image_aspect(dst, dst_cpu, mali_image_aspect_plane(dst, r->dstSubresource.aspectMask),
                           src, src_cpu, mali_image_aspect_plane(src, r->srcSubresource.aspectMask),
                           r, info->flags);
      }
      sync_subres(dev, dst, &r->dstSubresource, true);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_TransitionImageLayout(VkDevice _device, uint32_t transitionCount,
                           const VkHostImageLayoutTransitionInfo *pTransitions)
{
   return VK_SUCCESS;
}
