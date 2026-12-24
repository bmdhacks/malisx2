/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * VkDeviceMemory over kbase. One kernel allocation per VkDeviceMemory, with
 * the blob's flags and memory class for each memory type. The host-visible
 * types are SAME_VA, so their CPU mapping exists from allocation on and
 * vkMapMemory makes no kernel call. Cache maintenance only for the
 * CPU-cached type when the GPU is not ACE-coherent. dma-buf imports are
 * GPU-mapped through kbase and CPU-mapped through the dma-buf fd.
 *
 * VK_EXT_map_memory_placed: a SAME_VA mapping cannot be moved, its address
 * is the GPU's too. When the application enabled memoryMapPlaced
 * (mali_device::placed_alloc), host-visible memory is made from a dma-buf
 * instead, which the CPU can map anywhere, and every vkMapMemory is a
 * mapping of its own.
 */

#include "mali_vk.h"
#include "mali_image.h"
#include "mali_memory.h"
#ifdef VK_USE_PLATFORM_ANDROID_KHR
#include "mali_wsi.h"
#endif

#include <errno.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <linux/dma-buf.h>

#include "util/log.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_util.h"

void
mali_memory_type_kbase_flags(const struct mali_physical_device *pdev,
                             uint32_t type_index, uint64_t *flags,
                             enum mali_kbase_mem_class *mem_class)
{
   switch (type_index) {
   case MALI_MEMORY_TYPE_UNCACHED:
      *flags = mali_kbase_mem_same_va_policy(MALI_KBASE_FLAGS_DEVICE_UNCACHED);
      *mem_class = MALI_KBASE_MEM_CLASS_DEVICE_CPU_UNCACHED;
      break;
   case MALI_MEMORY_TYPE_CACHED:
      /* Kernel coherency mode 1 is full ACE: the blob then asks for
       * system coherency and reports the type as host-coherent. */
      *flags = mali_kbase_mem_same_va_policy(pdev->props.coherency_mode == 1 ?
                                                MALI_KBASE_FLAGS_DEVICE_CACHED_ACE :
                                                MALI_KBASE_FLAGS_DEVICE_CACHED);
      *mem_class = MALI_KBASE_MEM_CLASS_DEVICE_CPU_CACHED;
      break;
   default:
      /* The blob's GPU-only pool for lazily allocated memory: GPU read and
       * write, no CPU access, fully committed. SAME_VA as well: the r44p1
       * kernel adds it to every allocation of a 64-bit client that is
       * neither executable nor FIXED/FIXABLE (KCTX_FORCE_SAME_VA, seen on
       * the device), so asking for it says what happens; the region's CPU
       * mapping is PROT_NONE and only reserves the address. */
      *flags = mali_kbase_mem_same_va_policy(MALI_KBASE_FLAGS_DEVICE_TRANSIENT);
      *mem_class = MALI_KBASE_MEM_CLASS_DEVICE_TRANSIENT;
      break;
   }
}

/* Allocation failures: the blob turns every failed backing allocation into
 * "device out of memory"; only a failed host allocation is host
 * memory. */
static VkResult
alloc_result(enum mali_kbase_result r)
{
   return r == MALI_KBASE_ERROR_OUT_OF_HOST_MEMORY ? VK_ERROR_OUT_OF_HOST_MEMORY
                                                   : VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

/* DMA_BUF_IOCTL_SYNC around CPU access to an imported dma-buf. A file that
 * is not a dma-buf (the host tests use a memfd) answers ENOTTY; there is
 * nothing to synchronize then. */
static void
dmabuf_sync(struct mali_device_memory *mem, uint64_t flags)
{
   struct dma_buf_sync s = {.flags = flags | DMA_BUF_SYNC_RW};
   int ret;
   do {
      ret = ioctl(mem->dmabuf_fd, DMA_BUF_IOCTL_SYNC, &s);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   if (ret == -1 && errno != ENOTTY)
      mesa_logw("malisx2: DMA_BUF_IOCTL_SYNC 0x%llx on fd %d failed: %s",
                (unsigned long long)s.flags, mem->dmabuf_fd, strerror(errno));
}

int64_t
mali_dmabuf_fd_size(int fd)
{
   const off_t cur = lseek(fd, 0, SEEK_CUR);
   const off_t end = lseek(fd, 0, SEEK_END);
   if (cur >= 0)
      lseek(fd, cur, SEEK_SET);
   return end > 0 ? (int64_t)end : -1;
}

static VkResult
import_dmabuf(struct mali_device *dev, struct mali_device_memory *mem, int fd)
{
   /*
    * As the blob: MEM_IMPORT type UMM with the import flags (no memory
    * group: the kernel asks the memory group manager for imports), then a
    * sticky map so the pages are on the GPU from now on.
    *
    * Both refusals are logged whatever the runtime's debug settings: they
    * reach the application as a bare VK_ERROR_INVALID_EXTERNAL_HANDLE, and
    * which of the two it was (and the sizes involved) is what tells a bad
    * fd from a kernel that refuses the buffer.
    */
   enum mali_kbase_result r =
      mali_kbase_import_dmabuf(dev->kbase, fd, MALI_KBASE_FLAGS_IMPORT, 0, true, &mem->bo);
   if (r != MALI_KBASE_SUCCESS) {
      mesa_loge("malisx2: kbase refused to import dma-buf fd %d (%llu bytes wanted, the fd says "
                "%lld): %s (errno %d)", fd, (unsigned long long)mem->vk.size,
                (long long)mali_dmabuf_fd_size(fd), mali_kbase_result_str(r),
                dev->kbase->import_errno);
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "cannot import dma-buf fd %d: %s", fd, mali_kbase_result_str(r));
   }

   if (mem->vk.size > mem->bo.size) {
      /* mali_kbase_free clears the region: read what the log needs first. */
      const unsigned long long region = mem->bo.size;
      mali_kbase_free(dev->kbase, &mem->bo);
      mesa_loge("malisx2: dma-buf fd %d is %llu bytes to kbase (%lld by the fd, CPU page size "
                "%ld), %llu bytes were requested", fd, region,
                (long long)mali_dmabuf_fd_size(fd), sysconf(_SC_PAGESIZE),
                (unsigned long long)mem->vk.size);
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "dma-buf fd %d has %llu bytes, %llu requested", fd, region,
                       (unsigned long long)mem->vk.size);
   }

   /* A successful import owns the fd (Vulkan spec); we keep it for CPU
    * mapping and close it when the memory is freed. */
   mem->dmabuf_fd = fd;
   return VK_SUCCESS;
}

/* Host-visible memory of a device with memoryMapPlaced: a dma-buf of our
 * own, imported into kbase. Failures are logged whatever the runtime's debug
 * settings, as in import_dmabuf: the application sees only an allocation
 * that failed. */
static VkResult
alloc_placeable(struct mali_device *dev, struct mali_device_memory *mem)
{
   const bool cached = !(mem->props & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   int fd = -1;
   VkResult result = dev->placed_alloc(dev, mem->vk.size, cached, &fd);
   if (result != VK_SUCCESS) {
      mesa_loge("malisx2: no %s dma-buf of %llu bytes for memory that can be mapped placed",
                cached ? "cached" : "uncached", (unsigned long long)mem->vk.size);
      return result;
   }

   enum mali_kbase_result r =
      mali_kbase_import_dmabuf(dev->kbase, fd, MALI_KBASE_FLAGS_IMPORT, 0, true, &mem->bo);
   if (r != MALI_KBASE_SUCCESS) {
      mesa_loge("malisx2: kbase refused to import our dma-buf of %llu bytes: %s (errno %d)",
                (unsigned long long)mem->vk.size, mali_kbase_result_str(r),
                dev->kbase->import_errno);
      result = vk_error(dev, alloc_result(r));
      goto fail_fd;
   }
   void *cpu = MAP_FAILED;
   if (mem->bo.size >= mem->vk.size)
      cpu = mmap(NULL, mem->bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
   if (cpu == MAP_FAILED) {
      mesa_loge("malisx2: cannot map our dma-buf of %llu bytes (%llu wanted)",
                (unsigned long long)mem->bo.size, (unsigned long long)mem->vk.size);
      result = vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      goto fail_bo;
   }
   mem->placed_fd = fd;
   mem->bo.cpu = cpu;
   /* Cache maintenance is by address, through this view, as for our own
    * cached memory. The flags kbase returns for an import do not say how the
    * dma-buf is cached. */
   mem->bo.attrs &= ~(MALI_KBASE_BO_CPU_CACHED | MALI_KBASE_BO_SYSTEM_COHERENT |
                      MALI_KBASE_BO_KERNEL_SYNC);
   if (cached)
      mem->bo.attrs |= MALI_KBASE_BO_CPU_CACHED;
   return VK_SUCCESS;

fail_bo:
   mali_kbase_free(dev->kbase, &mem->bo);
fail_fd:
   close(fd);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_AllocateMemory(VkDevice _device, const VkMemoryAllocateInfo *pAllocateInfo,
                    const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMem)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   struct mali_physical_device *pdev = mali_device_physical(dev);
   const uint32_t type = pAllocateInfo->memoryTypeIndex;

   if (type >= pdev->memory.memoryTypeCount)
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "memory type %u does not exist", type);

   const VkImportMemoryFdInfoKHR *fd_info =
      vk_find_struct_const(pAllocateInfo->pNext, IMPORT_MEMORY_FD_INFO_KHR);
   if (fd_info && !fd_info->handleType)
      fd_info = NULL;
   if (fd_info && fd_info->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "import of handle type 0x%x (only dma-buf is supported)",
                       fd_info->handleType);

   /*
    * An AHardwareBuffer: a BLOB as a buffer's memory, another format as a
    * dedicated image's (laid out from the buffer, mali_android.c), and for
    * export a new buffer allocated here first. Imported as its dma-buf, by
    * the same path as an fd import. The chain is rebuilt without the AHB
    * structs before the runtime's memory object sees it (its AHB code is
    * not built: ANDROID_API_LEVEL is undefined), keeping the dedicated
    * allocation and the allocation flags.
    */
#ifdef VK_USE_PLATFORM_ANDROID_KHR
   const VkImportAndroidHardwareBufferInfoANDROID *ahb_info =
      __vk_find_struct((void *)pAllocateInfo->pNext,
                       VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID);
   const VkExportMemoryAllocateInfo *ahb_export =
      vk_find_struct_const(pAllocateInfo->pNext, EXPORT_MEMORY_ALLOCATE_INFO);
   if (ahb_export && !(ahb_export->handleTypes &
                       VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID))
      ahb_export = NULL;
   if (ahb_info || ahb_export) {
      const VkMemoryDedicatedAllocateInfo *d =
         vk_find_struct_const(pAllocateInfo->pNext, MEMORY_DEDICATED_ALLOCATE_INFO);
      const VkMemoryAllocateFlagsInfo *fl =
         vk_find_struct_const(pAllocateInfo->pNext, MEMORY_ALLOCATE_FLAGS_INFO);
      struct mali_image *image =
         d && d->image != VK_NULL_HANDLE ? mali_image_from_handle(d->image) : NULL;
      struct AHardwareBuffer *ahb = ahb_info ? ahb_info->buffer : NULL;
      VkResult r = VK_SUCCESS;
      if (!ahb)
         r = mali_android_alloc_ahb(dev, image, pAllocateInfo->allocationSize,
                                    MALI_AHB_USAGE_CPU_READ_OFTEN, &ahb);
      if (r != VK_SUCCESS)
         return r;
      int fd = -1;
      uint64_t size = 0;
      r = mali_android_import_ahb(dev, ahb, image, &fd, &size);
      if (r != VK_SUCCESS) {
         if (!ahb_info)
            mali_android_ahb_ref(ahb, false);
         return r;
      }
      /* The memory holds a reference: the new buffer's own, or one more on
       * the application's. */
      if (ahb_info)
         mali_android_ahb_ref(ahb, true);
      VkImportMemoryFdInfoKHR fdi = {
         .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
         .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, .fd = fd};
      VkMemoryDedicatedAllocateInfo ded;
      VkMemoryAllocateFlagsInfo flags;
      const void **tail = &fdi.pNext;
      if (d) {
         ded = *d;
         ded.pNext = NULL;
         *tail = &ded;
         tail = &ded.pNext;
      }
      if (fl) {
         flags = *fl;
         flags.pNext = NULL;
         *tail = &flags;
      }
      VkMemoryAllocateInfo ai = *pAllocateInfo;
      ai.pNext = &fdi;
      /* An image buffer's memory is the whole buffer, whatever the
       * application asked (0 for an export: an AHB image has no memory
       * requirements before it is bound). */
      if (image || !ai.allocationSize)
         ai.allocationSize = size;
      r = mali_AllocateMemory(_device, &ai, pAllocator, pMem);
      if (r != VK_SUCCESS) {
         close(fd);                      /* a failed import does not own it */
         mali_android_ahb_ref(ahb, false);
         return r;
      }
      mali_device_memory_from_handle(*pMem)->ahb = ahb;
      return VK_SUCCESS;
   }
#endif
   const VkExportMemoryAllocateInfo *export_info =
      vk_find_struct_const(pAllocateInfo->pNext, EXPORT_MEMORY_ALLOCATE_INFO);
   const bool export_dmabuf =
      export_info && (export_info->handleTypes & VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
   if (export_info && export_info->handleTypes && !export_dmabuf)
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "memory export (handle types 0x%x): only dma-buf is supported",
                       export_info->handleTypes);
   /* An exportable allocation is a swapchain image for VK_KHR_display: a
    * scanout buffer allocated by the display's DRM node (GBM) and imported
    * into kbase, with the dma-buf handed to the client. */
   const VkMemoryDedicatedAllocateInfo *dedicated_info =
      vk_find_struct_const(pAllocateInfo->pNext, MEMORY_DEDICATED_ALLOCATE_INFO);
   if (export_dmabuf && (!dedicated_info || dedicated_info->image == VK_NULL_HANDLE))
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "an exportable allocation must be a dedicated image allocation");

   if (!fd_info && pAllocateInfo->allocationSize > pdev->vk.properties.maxMemoryAllocationSize)
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "allocation of %llu bytes is above maxMemoryAllocationSize",
                       (unsigned long long)pAllocateInfo->allocationSize);

   struct mali_device_memory *mem =
      vk_device_memory_create(&dev->vk, pAllocateInfo, pAllocator, sizeof(*mem));
   if (!mem)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   mem->dmabuf_fd = -1;
   mem->placed_fd = -1;
   mem->props = pdev->memory.memoryTypes[type].propertyFlags;

   VkResult result;
   if (fd_info) {
      result = import_dmabuf(dev, mem, fd_info->fd);
   } else if (export_dmabuf) {
#ifndef __ANDROID__
      struct mali_image *image =
         mali_image_from_handle(dedicated_info->image);
      const unsigned width = image->vk.extent.width;
      const unsigned height = image->vk.extent.height;
      uint32_t stride = 0;
      uint64_t size = 0;
      int fd = -1;
      result = mali_wsi_alloc_scanout(pdev, image->vk.format, width, height, &stride, &size, &fd);
      if (result != VK_SUCCESS)
         goto out;
      /* The image was laid out when it was created, and the display and
       * the GPU have to agree on the row pitch. */
      if (stride != image->planes[0].layout.slices[0].row_stride || size < mem->vk.size) {
         mesa_loge("malisx2: scanout buffer %ux%u: stride %u (image %u) or size %llu "
                   "(image %llu) disagrees with the image layout",
                   width, height, stride, image->planes[0].layout.slices[0].row_stride,
                   (unsigned long long)size, (unsigned long long)mem->vk.size);
         close(fd);
         result = vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         goto out;
      }
      const enum mali_kbase_result r =
         mali_kbase_import_dmabuf(dev->kbase, fd, MALI_KBASE_FLAGS_IMPORT, 0, true, &mem->bo);
      if (r != MALI_KBASE_SUCCESS) {
         close(fd);
         result = vk_errorf(dev, alloc_result(r), "import of the scanout dma-buf: %s",
                            mali_kbase_result_str(r));
         goto out;
      }
      mem->dmabuf_fd = fd;
      mem->scanout = true;
#else
      result = vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                         "memory export is not supported on Android");
      goto out;
#endif
   } else if (dev->placed_alloc && (mem->props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
      result = alloc_placeable(dev, mem);
   } else {
      struct mali_kbase_alloc_info ai = {.size = mem->vk.size};
      mali_memory_type_kbase_flags(pdev, type, &ai.flags, &ai.mem_class);
      enum mali_kbase_result r = mali_kbase_alloc(dev->kbase, &ai, &mem->bo);
      result = r == MALI_KBASE_SUCCESS ?
                  VK_SUCCESS :
                  vk_errorf(dev, alloc_result(r), "allocation of %llu bytes (type %u): %s",
                            (unsigned long long)mem->vk.size, type,
                            mali_kbase_result_str(r));
   }
out:
   if (result != VK_SUCCESS) {
      vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
      return result;
   }

   /* VK_EXT_memory_budget's heapUsage: the kbase region's real size (page
    * rounded), not the requested size. */
   p_atomic_add(&pdev->heap_used, (int64_t)mem->bo.size);

   *pMem = mali_device_memory_to_handle(mem);
   return VK_SUCCESS;
}

/* The memory types a dma-buf can be imported into: the host-visible ones,
 * as for any image or buffer (an import is CPU-mapped through its fd, with
 * DMA_BUF_IOCTL_SYNC around CPU access whatever the type). */
VKAPI_ATTR VkResult VKAPI_CALL
mali_GetMemoryFdPropertiesKHR(VkDevice _device, VkExternalMemoryHandleTypeFlagBits handleType,
                              int fd, VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   VK_FROM_HANDLE(mali_device, dev, _device);

   if (handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT || fd < 0)
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "fd %d of handle type 0x%x (only dma-buf is supported)", fd, handleType);
   pMemoryFdProperties->memoryTypeBits = MALI_MEMORY_TYPES_HOST_VISIBLE;
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
mali_FreeMemory(VkDevice _device, VkDeviceMemory _mem,
                const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   VK_FROM_HANDLE(mali_device_memory, mem, _mem);

   if (!mem)
      return;

   p_atomic_add(&mali_device_physical(dev)->heap_used, -(int64_t)mem->bo.size);

   if (mem->dmabuf_fd >= 0) {
      if (mem->map)
         dmabuf_sync(mem, DMA_BUF_SYNC_END);
      if (mem->dmabuf_map)
         munmap(mem->dmabuf_map, mem->vk.size);
   } else if (mem->mapped_hi > mem->mapped_lo &&
              (mem->props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
              !(mem->props & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
      /*
       * As the blob: dirty CPU cache lines of what was mapped must not be
       * written back later into pages the kernel has handed to someone
       * else.
       */
      mali_kbase_bo_invalidate(dev->kbase, &mem->bo, mem->mapped_lo,
                               mem->mapped_hi - mem->mapped_lo);
   }
   if (mem->own_map)
      munmap(mem->own_map, mem->own_map_size);
   if (mem->placed_fd >= 0) {
      munmap(mem->bo.cpu, mem->bo.size);
      close(mem->placed_fd);
   }

   mali_kbase_free(dev->kbase, &mem->bo);
   if (mem->dmabuf_fd >= 0)
      close(mem->dmabuf_fd);
#ifdef VK_USE_PLATFORM_ANDROID_KHR
   if (mem->ahb)
      mali_android_ahb_ref(mem->ahb, false);
#endif
   vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
}

/*
 * A mapping of [offset, offset + size) of fd, at placed or, when that is
 * NULL, where the kernel likes. MAP_FAILED with errno on failure.
 */
static void *
map_dmabuf(int fd, uint64_t offset, uint64_t size, void *placed)
{
   void *p = mmap(placed, size, PROT_READ | PROT_WRITE, MAP_SHARED | (placed ? MAP_FIXED : 0),
                  fd, offset);
   if (p == MAP_FAILED && placed) {
      /* The kernel may have taken down what was at placed before the dma-buf
       * refused. Reserve the range again, so that nothing else is mapped
       * into the application's addresses. Without MAP_FIXED the address is a
       * request, which is granted only if the range is free. */
      const int err = errno;
      void *r = mmap(placed, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                     -1, 0);
      if (r != MAP_FAILED && r != placed)
         munmap(r, size);
      errno = err;
   }
   return p;
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_MapMemory2KHR(VkDevice _device, const VkMemoryMapInfoKHR *pMemoryMapInfo,
                   void **ppData)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   VK_FROM_HANDLE(mali_device_memory, mem, pMemoryMapInfo->memory);

   if (!mem) {
      *ppData = NULL;
      return VK_SUCCESS;
   }
   if (!(mem->props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED, "memory is not host-visible");
   if (mem->map)
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED, "memory is already mapped");

   const uint64_t offset = pMemoryMapInfo->offset;
   const uint64_t size = vk_device_memory_range(&mem->vk, offset, pMemoryMapInfo->size);
   const VkMemoryMapPlacedInfoEXT *placed =
      pMemoryMapInfo->flags & VK_MEMORY_MAP_PLACED_BIT_EXT ?
         vk_find_struct_const(pMemoryMapInfo->pNext, MEMORY_MAP_PLACED_INFO_EXT) : NULL;
   uint8_t *base;

   if (dev->placed_alloc) {
      /* Our own dma-buf, or one the application imported. A placed map's
       * offset is a multiple of the page size (minPlacedMemoryMapAlignment);
       * another one's need not be. */
      const uint64_t in_page = placed ? 0 : offset % sysconf(_SC_PAGESIZE);
      void *p = map_dmabuf(mem->placed_fd >= 0 ? mem->placed_fd : mem->dmabuf_fd,
                           offset - in_page, size + in_page,
                           placed ? placed->pPlacedAddress : NULL);
      if (p == MAP_FAILED)
         return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                          "mmap of [0x%llx, +0x%llx) at %p failed: %s",
                          (unsigned long long)offset, (unsigned long long)size,
                          placed ? placed->pPlacedAddress : NULL, strerror(errno));
      mem->own_map = p;
      mem->own_map_size = size + in_page;
      if (mem->dmabuf_fd >= 0)
         dmabuf_sync(mem, DMA_BUF_SYNC_START);
      base = (uint8_t *)p + in_page - offset;
   } else if (placed) {
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED, "memoryMapPlaced is not enabled");
   } else if (mem->dmabuf_fd >= 0) {
      if (!mem->dmabuf_map) {
         void *p = mmap(NULL, mem->vk.size, PROT_READ | PROT_WRITE, MAP_SHARED,
                        mem->dmabuf_fd, 0);
         if (p == MAP_FAILED)
            return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                             "mmap of dma-buf fd %d failed: %s", mem->dmabuf_fd,
                             strerror(errno));
         mem->dmabuf_map = p;
      }
      dmabuf_sync(mem, DMA_BUF_SYNC_START);
      base = mem->dmabuf_map;
   } else {
      /* SAME_VA memory: the mapping made at allocation. */
      base = mem->bo.cpu;
      if (!base)
         return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED, "memory has no CPU mapping");
   }

   mem->map = base + offset;
   if (mem->mapped_hi == mem->mapped_lo) {
      mem->mapped_lo = offset;
      mem->mapped_hi = offset + size;
   } else {
      mem->mapped_lo = MIN2(mem->mapped_lo, offset);
      mem->mapped_hi = MAX2(mem->mapped_hi, offset + size);
   }
   *ppData = mem->map;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_UnmapMemory2KHR(VkDevice _device, const VkMemoryUnmapInfoKHR *pMemoryUnmapInfo)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   VK_FROM_HANDLE(mali_device_memory, mem, pMemoryUnmapInfo->memory);

   if (!mem || !mem->map)
      return VK_SUCCESS;
   if (mem->own_map) {
      if (!(pMemoryUnmapInfo->flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT))
         munmap(mem->own_map, mem->own_map_size);
      else if (mmap(mem->own_map, mem->own_map_size, PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) == MAP_FAILED)
         return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED, "cannot reserve %p: %s",
                          mem->own_map, strerror(errno));
      /* The addresses are the application's now. */
      mem->own_map = NULL;
   }
   /* No cache maintenance. The SAME_VA mapping stays: unmapping it
    * would free the memory. The dma-buf mapping of a device without
    * memoryMapPlaced stays until vkFreeMemory. */
   if (mem->dmabuf_fd >= 0)
      dmabuf_sync(mem, DMA_BUF_SYNC_END);
   mem->map = NULL;
   return VK_SUCCESS;
}

static VkResult
sync_ranges(struct mali_device *dev, uint32_t count, const VkMappedMemoryRange *ranges,
            bool flush)
{
   for (uint32_t i = 0; i < count; i++) {
      VK_FROM_HANDLE(mali_device_memory, mem, ranges[i].memory);

      /* Host-coherent types need nothing. */
      if (mem->props & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
         continue;
      const uint64_t size = vk_device_memory_range(&mem->vk, ranges[i].offset, ranges[i].size);
      if (!size)
         continue;

      if (mem->dmabuf_fd >= 0) {
         dmabuf_sync(mem, flush ? DMA_BUF_SYNC_END : DMA_BUF_SYNC_START);
         continue;
      }

      enum mali_kbase_result r =
         flush ? mali_kbase_bo_flush(dev->kbase, &mem->bo, ranges[i].offset, size)
               : mali_kbase_bo_invalidate(dev->kbase, &mem->bo, ranges[i].offset, size);
      if (r != MALI_KBASE_SUCCESS)
         return vk_errorf(dev, alloc_result(r), "%s of [0x%llx, +0x%llx) failed: %s",
                          flush ? "flush" : "invalidate",
                          (unsigned long long)ranges[i].offset, (unsigned long long)size,
                          mali_kbase_result_str(r));
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_FlushMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount,
                             const VkMappedMemoryRange *pMemoryRanges)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   return sync_ranges(dev, memoryRangeCount, pMemoryRanges, true);
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_InvalidateMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount,
                                  const VkMappedMemoryRange *pMemoryRanges)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   return sync_ranges(dev, memoryRangeCount, pMemoryRanges, false);
}

/*
 * VK_KHR_external_memory_fd: the dma-buf an exportable allocation was made
 * from. Only a scanout allocation (a VK_KHR_display swapchain image, made
 * from a GBM buffer object) has one; an ordinary kbase allocation cannot be
 * exported on the kernels this driver runs on (there is no fd ioctl for it).
 * wsi_common_display asks for it to turn each swapchain image into a DRM
 * framebuffer.
 */
VKAPI_ATTR VkResult VKAPI_CALL
mali_GetMemoryFdKHR(VkDevice _device, const VkMemoryGetFdInfoKHR *pGetFdInfo, int *pFd)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   VK_FROM_HANDLE(mali_device_memory, mem, pGetFdInfo->memory);

   if (pGetFdInfo->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "handle type 0x%x: only dma-buf can be exported",
                       pGetFdInfo->handleType);
   if (mem->dmabuf_fd < 0)
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "memory was not allocated for export");
   const int fd = dup(mem->dmabuf_fd);
   if (fd < 0)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   *pFd = fd;
   return VK_SUCCESS;
}
