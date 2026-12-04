/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * The per-arch half of format support (mali_formats.c): image and buffer
 * features from Mesa's format table of this arch (pan_format.c, built once
 * per arch) and the GPU's compressed-format bits. The arches' tables
 * differ in a few entries (v9 has no R10X6-style formats and numbers the
 * narrow ASTC formats differently from v11; v7 gives compressed formats
 * their own hardware format, not an interchange one); each arch answers
 * from its own.
 */

#ifndef PAN_ARCH
#error "mali_format_table.c is built per arch: PAN_ARCH must be set"
#endif

#include "mali_vk.h"
#include "mali_arch.h"
#include "mali_image.h"

#include "pan_format.h"

#include "util/format/u_format.h"
#include "util/u_math.h"
#include "vk_format.h"

static const struct pan_format *
pan_fmt(enum pipe_format p)
{
   return GENX(pan_format_from_pipe_format)(p);
}

/* Compressed formats are optional in the hardware: TEXTURE_FEATURES_0 has
 * one bit per compressed texture format (pan_query_compressed_formats). */
static uint32_t
compressed_format_bits(const struct mali_physical_device *pdev)
{
   return pdev->props.texture_features[0] ? pdev->props.texture_features[0]
                                          : pdev->props.raw_texture_features[0];
}

/*
 * The BCn formats. v7, v9 and v10 sample the ones the GPU's
 * TEXTURE_FEATURES_0 has (format_image_features); the G52, the G57 and
 * the RK3588's G610 (0xc1ffff9e) have all of BC1-7. BC is a per-SoC
 * option: the G615 has none of their bits (0xc7fe001e), and v11 answers no
 * for them, as Arm's blob does, a GPU of that generation that had them
 * not having been tried. The v9+ plane descriptor needs a BCn clump format
 * (mali_image_view.c); without one the data is read as raw 64- or 128-bit
 * texels.
 */
static bool
is_bc_format(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
   case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
   case VK_FORMAT_BC2_UNORM_BLOCK:
   case VK_FORMAT_BC2_SRGB_BLOCK:
   case VK_FORMAT_BC3_UNORM_BLOCK:
   case VK_FORMAT_BC3_SRGB_BLOCK:
   case VK_FORMAT_BC4_UNORM_BLOCK:
   case VK_FORMAT_BC4_SNORM_BLOCK:
   case VK_FORMAT_BC5_UNORM_BLOCK:
   case VK_FORMAT_BC5_SNORM_BLOCK:
   case VK_FORMAT_BC6H_UFLOAT_BLOCK:
   case VK_FORMAT_BC6H_SFLOAT_BLOCK:
   case VK_FORMAT_BC7_UNORM_BLOCK:
   case VK_FORMAT_BC7_SRGB_BLOCK:
      return true;
   default:
      return false;
   }
}

static bool
pipe_format_supported(const struct mali_physical_device *pdev, enum pipe_format p)
{
   if (p == PIPE_FORMAT_NONE || !pan_fmt(p)->hw)
      return false;
   /* No YCbCr conversion support (and Mesa's subsampled RGB formats are
    * YUV to the hardware). */
   if (pan_format_is_yuv(p))
      return false;
   if (util_format_is_compressed(p) &&
       !(compressed_format_bits(pdev) & BITFIELD_BIT(pan_fmt(p)->texfeat_bit)))
      return false;
   return true;
}

VkFormatFeatureFlags
MALI_PER_ARCH(format_image_features)(const struct mali_physical_device *pdev, VkFormat format)
{
   /*
    * v7 and v9: the BCn formats the GPU's TEXTURE_FEATURES_0 has (all of
    * BC1-7 on the T618's Mali-G52 and the T820's Mali-G57, 0xf7fffffe), as
    * sampled images with linear filtering, transfer source and
    * destination: the layout (u-interleaved tiles of 4x4 blocks) and the
    * block copies are the ones the other compressed formats use. With all
    * of BC1-7 that is textureCompressionBC (mali_physical_device.c
    * bc_formats_complete): hakuX asks per format (BC1-3), Dolphin for the
    * feature, and then they upload their BC textures as they are, a
    * quarter to an eighth of the BGRA8 they decode them to otherwise.
    * v10 the same way (the G610, 0xc1ffff9e): its Generic Plane takes the
    * same BCn clump formats as v9's, plus the level's size, as the ETC2
    * formats already sampled there. Not on v11: no BCn texture has been
    * sampled on one through this driver yet.
    */
   if (is_bc_format(format) && PAN_ARCH != 7 && PAN_ARCH != 9 && PAN_ARCH != 10)
      return 0;

   enum pipe_format planes[MALI_IMAGE_MAX_PLANES];
   const unsigned nplanes = mali_format_planes(format, planes);
   if (!nplanes)
      return 0;
   for (unsigned i = 0; i < nplanes; i++)
      if (!pipe_format_supported(pdev, planes[i]))
         return 0;

   const enum pipe_format p = vk_format_to_pipe_format(format);
   if (!pipe_format_supported(pdev, p))
      return 0;

   /* The copies between buffers and images move a texel as one unsigned
    * integer of 1, 2, 4, 8 or 16 bytes (mali_cmd_image.c uint_format), so
    * a 3, 6 or 12 byte texel (RGB8, RGB16, RGB32) cannot be uploaded or
    * read back. Those formats stay vertex formats only. */
   if (!util_format_is_compressed(p) && !util_is_power_of_two_nonzero(util_format_get_blocksize(p)))
      return 0;

   const struct pan_format *f = pan_fmt(p);
   const bool integer = util_format_is_pure_integer(p);
   VkFormatFeatureFlags feat = 0;

   if (f->bind & PAN_BIND_SAMPLER_VIEW) {
      feat |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT |
              VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
      /* Integer and scaled formats filter nearest only; so do the 16-bit
       * normalized RGB formats (Arm's blob: 0xc401 on the G52). */
      if (!integer && !util_format_is_scaled(p) &&
          p != PIPE_FORMAT_R16G16B16_UNORM && p != PIPE_FORMAT_R16G16B16_SNORM)
         feat |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
   }

   if (f->bind & PAN_BIND_RENDER_TARGET) {
      feat |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
      /* The blob reports no blending for integer formats (R32_UINT is
       * 0xcc87); Vulkan never blends them. */
      if (!integer)
         feat |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
   }

   if (f->bind & PAN_BIND_STORAGE_IMAGE) {
      feat |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
      if (p == PIPE_FORMAT_R32_UINT || p == PIPE_FORMAT_R32_SINT)
         feat |= VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT;
   }

   if (f->bind & PAN_BIND_DEPTH_STENCIL)
      feat |= VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
#if PAN_ARCH < 9
   /* v7 blits depth and stencil through a frame shader that writes them
    * (mali_cmd_image.c), so its sampleable depth/stencil formats are blit
    * destinations too (nearest only, identical formats, as Vulkan asks). */
   if ((f->bind & PAN_BIND_DEPTH_STENCIL) && (f->bind & PAN_BIND_SAMPLER_VIEW))
      feat |= VK_FORMAT_FEATURE_BLIT_DST_BIT;
#endif

   return feat;
}

VkFormatFeatureFlags
MALI_PER_ARCH(format_buffer_features)(const struct mali_physical_device *pdev, VkFormat format)
{
   const enum pipe_format p = vk_format_to_pipe_format(format);
   if (vk_format_get_plane_count(format) != 1 || !pipe_format_supported(pdev, p))
      return 0;

   const struct pan_format *f = pan_fmt(p);
   VkFormatFeatureFlags feat = 0;

   /* sRGB vertex formats are rejected, as panvk does (Vulkan-Docs issue
    * 2214). */
   if ((f->bind & PAN_BIND_VERTEX_BUFFER) && !util_format_is_srgb(p))
      feat |= VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
   if (f->bind & PAN_BIND_TEXEL_BUFFER)
      feat |= VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT |
              VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT;
   if ((f->bind & PAN_BIND_TEXEL_BUFFER) &&
       (p == PIPE_FORMAT_R32_UINT || p == PIPE_FORMAT_R32_SINT))
      feat |= VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
   return feat;
}

