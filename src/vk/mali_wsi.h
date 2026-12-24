/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * What the Android window system needs from the driver, in terms that do
 * not need Android's headers, so the host tests can call it. The Android
 * entry points in mali_android.c unwrap the loader's structures and call
 * these.
 */

#ifndef MALI_WSI_H
#define MALI_WSI_H

#include <stdbool.h>
#include <stdint.h>

#include "vulkan/vulkan_core.h"

struct AHardwareBuffer;
struct mali_device;
struct mali_image;
struct mali_physical_device;
struct mali_queue;

/* gralloc usage bits (hardware/gralloc.h, gralloc1.h; the 64-bit gralloc 4
 * BufferUsage has the same values). */
#define MALI_GRALLOC_USAGE_HW_TEXTURE 0x100ull  /* GPU_TEXTURE (consumer) */
#define MALI_GRALLOC_USAGE_HW_RENDER  0x200ull  /* GPU_RENDER_TARGET (producer) */

#define MALI_GRALLOC_USAGE_CPU_READ_RARELY 0x2ull

/* AHardwareBuffer formats and usage bits (the NDK's
 * android/hardware_buffer.h; the usage bits are gralloc's). */
#define MALI_AHB_FORMAT_R8G8B8A8_UNORM     0x01
#define MALI_AHB_FORMAT_R8G8B8X8_UNORM     0x02
#define MALI_AHB_FORMAT_R8G8B8_UNORM       0x03
#define MALI_AHB_FORMAT_R5G6B5_UNORM       0x04
#define MALI_AHB_FORMAT_B8G8R8A8_UNORM     0x05
#define MALI_AHB_FORMAT_R16G16B16A16_FLOAT 0x16
#define MALI_AHB_FORMAT_BLOB               0x21
#define MALI_AHB_FORMAT_R10G10B10A2_UNORM  0x2b
#define MALI_AHB_FORMAT_R8_UNORM           0x38
#define MALI_AHB_FORMAT_R16_UINT           0x39
#define MALI_AHB_FORMAT_R16G16_UINT        0x3a

#define MALI_AHB_USAGE_CPU_READ_RARELY    0x2ull
#define MALI_AHB_USAGE_CPU_READ_OFTEN     0x3ull
#define MALI_AHB_USAGE_CPU_WRITE_OFTEN    0x30ull
#define MALI_AHB_USAGE_GPU_SAMPLED_IMAGE  0x100ull
#define MALI_AHB_USAGE_GPU_FRAMEBUFFER    0x200ull
#define MALI_AHB_USAGE_GPU_DATA_BUFFER    0x1000000ull

/*
 * The Vulkan format of an AHardwareBuffer format, by the spec's
 * "AHardwareBuffer Format Equivalence" table, for the colour formats this
 * driver imports (VK_FORMAT_UNDEFINED for the rest: depth and stencil,
 * YUV, implementation-defined and vendor formats), and the reverse
 * (0 for a format without an equivalent).
 */
VkFormat mali_ahb_vk_format(uint32_t ahb_format);
uint32_t mali_ahb_format(VkFormat format);

/*
 * An AHardwareBuffer as AHardwareBuffer_describe and its native handle
 * describe it: the handle is read as ints (version, numFds, numInts, then
 * the fds and the ints), stride is in pixels (0 when gralloc does not say)
 * and the fds belong to the buffer.
 */
struct mali_ahb_desc {
   uint32_t format;          /* MALI_AHB_FORMAT_* or another AHB format */
   uint32_t width, height, layers;
   uint32_t stride;
   uint64_t usage;
   const int *handle;
};

/*
 * What the driver reads from the gralloc handle of an image buffer: the
 * dma-buf fd, the row pitch in bytes and the layout. The handle is
 * recognised as one of the Arm gralloc layouts this driver has seen (its
 * fd and int counts, the Arm magic at the expected place); for another,
 * name is NULL, the fd is the first dma-buf at least `wanted` bytes big and
 * the layout is taken to be linear only if the buffer is no bigger than
 * that (an AFBC buffer is always bigger than its rows).
 */
struct mali_ahb_layout {
   const char *name;         /* the handle layout, for the log */
   int fd;                   /* -1: none found */
   uint32_t row_stride;      /* bytes, 0 if the handle does not say */
   uint32_t modifiers;       /* Arm gralloc format modifier bits (16..31) */
   bool compressed;          /* not linear (AFBC or another modifier) */
   /* Compressed exactly as MALI_MOD_AFBC lays a plane out (16x16
    * superblocks, tiled headers, sparse bodies, no YUV transform), and
    * gralloc's size of the whole buffer to check that against (0: not
    * known). */
   bool afbc;
   uint64_t size;
};
void mali_ahb_handle_layout(const struct mali_ahb_desc *d, uint64_t wanted,
                            struct mali_ahb_layout *out);

/*
 * Lay out an image created for AHardwareBuffer memory (it is bound to that
 * memory by a dedicated allocation) from the buffer: linear, with the
 * buffer's row stride, layers back to back; or AFBC when gralloc
 * compressed it the way MALI_MOD_AFBC lays a plane out (the RG 477V's
 * gralloc for GPU render targets) and the image can be AFBC here (a
 * format with an AFBC mode on this arch, no format reinterpretation, no
 * storage), checked against gralloc's own size of the buffer. The
 * image's format, size and layers must match the buffer's, with one level
 * and one sample. VK_ERROR_INVALID_EXTERNAL_HANDLE, with a log line, for a
 * buffer that cannot be read (another compression, a stride the GPU cannot
 * take, no stride at all). *fd is the buffer's dma-buf (the handle's; not
 * a dup).
 */
VkResult mali_wsi_ahb_image_layout(struct mali_device *dev, struct mali_image *image,
                                   const struct mali_ahb_desc *d, int *fd);

/*
 * The usage bits that keep gralloc from choosing AFBC for a swapchain
 * image, from the value of ro.vendor.arm.gralloc.no_afbc_usage_flags (NULL
 * if the property could not be read). The property names the vendor usage
 * bit that this device's gralloc takes as "no AFBC". Vendors pick
 * different bits (0x20000000 on Unisoc, 0x0200000000000000 on MediaTek),
 * and a bit gralloc does not know is ignored, which leaves AFBC on. The
 * Pixels set no property: there the display controller took the rows we
 * wrote for AFBC headers, and the kernel panicked on the page fault.
 *
 * The property is not always readable from an application (SELinux), or
 * set. Then no vendor bit is guessed, since a wrong one is ignored or means
 * something else to another vendor's gralloc. The usage is CPU read
 * instead: Arm's gralloc allocates buffers the CPU can read as linear,
 * whatever the vendor's encoding of "no AFBC" is. *fallback is set when the
 * property gave no usable value (missing, not a number, or 0).
 */
uint64_t mali_wsi_no_afbc_usage(const char *property_value, bool *fallback);

/*
 * The no-AFBC usage bits swapchain buffers get on this system: on Android
 * from ro.vendor.arm.gralloc.no_afbc_usage_flags, read once
 * (mali_android.c); elsewhere there is no property service, so the answer
 * for an unreadable property.
 */
uint64_t mali_wsi_swapchain_no_afbc(void);

/*
 * The gralloc usage for swapchain images of this format and image usage
 * (vkGetSwapchainGrallocUsage2ANDROID semantics). As the blob: GPU texture
 * as consumer usage and GPU render target as producer usage whatever the
 * image usage. Unlike the blob, the producer usage always carries
 * no_afbc: we render linear images only, so gralloc must not pick AFBC.
 * VK_ERROR_FORMAT_NOT_SUPPORTED for a format or usage we cannot render or
 * write to linear images with.
 */
VkResult mali_wsi_gralloc_usage(struct mali_physical_device *pdev, VkFormat format,
                                VkImageUsageFlags usage, uint64_t no_afbc,
                                uint64_t *consumer, uint64_t *producer);

/*
 * The answer to vkGetPhysicalDeviceImageFormatProperties2 with the
 * Android-hardware-buffer handle type: the gralloc usage for a buffer
 * behind an image of this description. Android's loader asks this, before
 * or instead of vkGetSwapchainGrallocUsage2ANDROID, for the usage of every
 * swapchain buffer it allocates; the buffers then come back to the driver
 * as VkNativeBufferANDROID. So the answer is what
 * vkGetSwapchainGrallocUsage2ANDROID gives for the same format and usage,
 * consumer and producer usage combined, no-AFBC bits included. Only what
 * a swapchain image can be is supported: 2D, optimal tiling, no create
 * flags but the two a mutable-format swapchain adds.
 */
VkResult mali_wsi_ahb_usage(struct mali_physical_device *pdev,
                            const VkPhysicalDeviceImageFormatInfo2 *info, uint64_t *usage);

/*
 * Give a swapchain image the memory of a gralloc buffer: a linear layout
 * with the buffer's row stride (in pixels, as the loader passes it), the
 * dma-buf imported through kbase (a dup of dmabuf_fd; the caller keeps
 * its fd) and bound. The image owns the import from then on.
 */
VkResult mali_wsi_image_bind_buffer(struct mali_device *dev, struct mali_image *image,
                                    int dmabuf_fd, uint32_t stride_px,
                                    const VkAllocationCallbacks *alloc);

/*
 * The same for a gralloc handle's fds, when it is not known which of them
 * is the buffer: candidates are tried dma-bufs first and big enough ones
 * first (mali_wsi.c has the order), and the first import that works is
 * bound. On failure the log says what each fd is. fds are the caller's;
 * at most 8 are looked at.
 */
VkResult mali_wsi_image_bind_gralloc_fds(struct mali_device *dev, struct mali_image *image,
                                         const int *fds, unsigned nfds, uint32_t stride_px,
                                         const VkAllocationCallbacks *alloc);

/*
 * A swapchain image bound to the buffer of a native_handle_t (the fields
 * are read as ints: version, numFds, numInts, then the fds and ints) and the
 * row stride in pixels that the loader passes with it.
 *
 * Arm's gralloc 4, which Rockchip's and others' are built from, returns 0
 * as the stride of a buffer that the CPU is not going to read or write, and
 * the loader passes that on, so a stride of 0 is not an error: the row
 * pitch is then read from the private handle (the plane 0 byte stride that
 * gralloc itself keeps there), after checking that the handle is one of
 * those and agrees with the image. Without a stride and without such a
 * handle the buffer is refused. Otherwise as mali_wsi_image_bind_gralloc_fds.
 *
 * A buffer whose handle is known (mali_ahb_handle_layout) and says AFBC is
 * refused too: the image is written as rows.
 */
VkResult mali_wsi_image_bind_native_handle(struct mali_device *dev, struct mali_image *image,
                                           const int *handle, int stride_px,
                                           const VkAllocationCallbacks *alloc);

/*
 * vkAcquireImageANDROID: the display's release fence (a sync file, or -1
 * for "already signalled") becomes the payload of the semaphore and/or
 * the fence. Consumes fd on every path, success or not.
 */
VkResult mali_wsi_acquire(struct mali_device *dev, int fd, VkSemaphore semaphore,
                          VkFence fence);

/*
 * vkQueueSignalReleaseImageANDROID: one sync file that signals when every
 * semaphore's payload has signalled; the semaphores are waited on
 * (binary semaphore payloads are consumed). *out_fd is -1 when nothing is
 * pending.
 */
VkResult mali_wsi_release(struct mali_queue *queue, uint32_t count,
                          const VkSemaphore *semaphores, int *out_fd);

#ifdef VK_USE_PLATFORM_ANDROID_KHR
#include "vulkan/vk_android_native_buffer.h"

/* A swapchain image created or bound with a VkNativeBufferANDROID
 * (mali_android.c): mali_wsi_image_bind_buffer on the buffer's dma-buf. */
VkResult mali_android_bind_native_buffer(struct mali_device *dev, struct mali_image *image,
                                         const VkNativeBufferANDROID *nb,
                                         const VkAllocationCallbacks *alloc);
/* An AHardwareBuffer's dma-buf, duplicated into *fd, and its size in bytes
 * (mali_android.c): its memory is imported as a dma-buf's. A BLOB is a
 * buffer's memory (image NULL); another format is the memory of the
 * dedicated image, which is laid out from the buffer here. */
VkResult mali_android_import_ahb(struct mali_device *dev, const struct AHardwareBuffer *ahb,
                                 struct mali_image *image, int *fd, uint64_t *size);
/* A new AHardwareBuffer for memory allocated for export: one the dedicated
 * image can be imported from (linear, no-AFBC usage), or without an image a
 * BLOB of size bytes with cpu_read, one of the CPU_READ usages. *out holds
 * the one reference. */
VkResult mali_android_alloc_ahb(struct mali_device *dev, const struct mali_image *image,
                                uint64_t size, uint64_t cpu_read, struct AHardwareBuffer **out);
/* The dma-buf of a new BLOB of size bytes, for memory the application may
 * map where it likes (mali_device::placed_alloc). *fd is the caller's. */
VkResult mali_android_alloc_placeable(struct mali_device *dev, uint64_t size, bool cached,
                                      int *fd);
/* AHardwareBuffer_acquire or _release. */
void mali_android_ahb_ref(struct AHardwareBuffer *ahb, bool acquire);
#endif

#endif
