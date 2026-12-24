/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * Android only: the HAL module the Android Vulkan loader opens, and the
 * VK_ANDROID_native_buffer entry points it drives swapchains with. The
 * work is in mali_wsi.c; this file unwraps Android's structures.
 *
 * The loader (/system/lib64/libvulkan.so) loads the driver with
 * android_load_sphal_library or android_dlopen_ext (adrenotools hooks both
 * to substitute this library), looks up the symbol HMI, and opens device
 * "vk0" through it; from then on it only uses the three functions of
 * hwvulkan_device_t and vkGetInstanceProcAddr. Surfaces and swapchains
 * are the loader's; per swapchain image it calls vkCreateImage with a
 * VkNativeBufferANDROID, per acquire vkAcquireImageANDROID, per present
 * vkQueueSignalReleaseImageANDROID.
 */

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/system_properties.h>
#include <unistd.h>

#include <android/hardware_buffer.h>

#include <hardware/hwvulkan.h>

#include "util/log.h"
#include "util/u_atomic.h"
#include "util/u_call_once.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_util.h"

#include "mali_image.h"
#include "mali_memory.h"
#include "mali_vk.h"
#include "mali_wsi.h"

#define wsi_errorf(obj, result, ...)                                            \
   (mesa_loge("malisx2: WSI: " __VA_ARGS__), vk_errorf(obj, result, __VA_ARGS__))

/* ---------------------------------------------------------------------- */
/* The HAL module                                                          */

static int mali_hal_open(const struct hw_module_t *mod, const char *id,
                         struct hw_device_t **dev);

static_assert(HWVULKAN_DISPATCH_MAGIC == ICD_LOADER_MAGIC,
              "dispatchable handles start with the loader magic");

static hw_module_methods_t mali_hal_methods = {
   .open = mali_hal_open,
};

__attribute__((visibility("default"))) struct hwvulkan_module_t HAL_MODULE_INFO_SYM = {
   .common = {
      .tag = HARDWARE_MODULE_TAG,
      .module_api_version = HWVULKAN_MODULE_API_VERSION_0_1,
      .hal_api_version = HARDWARE_MAKE_API_VERSION(1, 0),
      .id = HWVULKAN_HARDWARE_MODULE_ID,
      .name = "malisx2 Vulkan driver (kbase)",
      .author = "ARMSX2 and bmdhacks",
      .methods = &mali_hal_methods,
   },
};

static int
mali_hal_close(struct hw_device_t *dev)
{
   /* Called when the loader unloads the driver. */
   free(container_of(dev, hwvulkan_device_t, common));
   return 0;
}

static int
mali_hal_open(const struct hw_module_t *mod, const char *id, struct hw_device_t **dev)
{
   if (mod != &HAL_MODULE_INFO_SYM.common || strcmp(id, HWVULKAN_DEVICE_0) != 0)
      return -1;

   hwvulkan_device_t *hal = calloc(1, sizeof(*hal));
   if (!hal)
      return -1;
   *hal = (hwvulkan_device_t){
      .common = {
         .tag = HARDWARE_DEVICE_TAG,
         .version = HWVULKAN_DEVICE_API_VERSION_0_1,
         .module = &HAL_MODULE_INFO_SYM.common,
         .close = mali_hal_close,
      },
      .EnumerateInstanceExtensionProperties =
         (PFN_vkEnumerateInstanceExtensionProperties)vk_icdGetInstanceProcAddr(
            NULL, "vkEnumerateInstanceExtensionProperties"),
      .CreateInstance =
         (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance"),
      .GetInstanceProcAddr =
         (PFN_vkGetInstanceProcAddr)vk_icdGetInstanceProcAddr(NULL, "vkGetInstanceProcAddr"),
   };
   *dev = &hal->common;
   return 0;
}

/* ---------------------------------------------------------------------- */
/* Gralloc usage                                                           */

static char no_afbc_property[PROP_VALUE_MAX];
static uint64_t no_afbc_usage;
static util_once_flag no_afbc_once = UTIL_ONCE_FLAG_INIT;

static void
no_afbc_usage_init(void)
{
   bool fallback;
   __system_property_get("ro.vendor.arm.gralloc.no_afbc_usage_flags", no_afbc_property);
   no_afbc_usage = mali_wsi_no_afbc_usage(no_afbc_property, &fallback);
   if (fallback)
      mesa_logw("malisx2: ro.vendor.arm.gralloc.no_afbc_usage_flags is not readable or "
                "not a usable value (\"%s\"); asking for buffers the CPU can read, which are "
                "linear", no_afbc_property);
}

uint64_t
mali_wsi_swapchain_no_afbc(void)
{
   util_call_once(&no_afbc_once, no_afbc_usage_init);
   return no_afbc_usage;
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_GetSwapchainGrallocUsage2ANDROID(VkDevice _device, VkFormat format,
                                      VkImageUsageFlags imageUsage,
                                      VkSwapchainImageUsageFlagsANDROID swapchainImageUsage,
                                      uint64_t *grallocConsumerUsage,
                                      uint64_t *grallocProducerUsage)
{
   VK_FROM_HANDLE(mali_device, dev, _device);

   /* Shared (front-buffer) presentation is not offered: sharedImage is
    * false, so the loader never asks for it. */
   if (swapchainImageUsage & VK_SWAPCHAIN_IMAGE_USAGE_SHARED_BIT_ANDROID)
      return wsi_errorf(dev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                       "shared presentable images are not supported");
   const VkResult result =
      mali_wsi_gralloc_usage(mali_device_physical(dev), format, imageUsage,
                             mali_wsi_swapchain_no_afbc(),
                             grallocConsumerUsage, grallocProducerUsage);
   /* Once per process: what gralloc is asked for decides whether a buffer
    * comes back linear, so it belongs next to the buffers' own log line. */
   static int logged_usage;
   if (result == VK_SUCCESS && p_atomic_cmpxchg(&logged_usage, 0, 1) == 0)
      mesa_logi("malisx2: WSI: gralloc usage for format %d, image usage 0x%x: consumer 0x%llx, "
                "producer 0x%llx (no-AFBC property \"%s\")", format, imageUsage,
                (unsigned long long)*grallocConsumerUsage,
                (unsigned long long)*grallocProducerUsage, no_afbc_property);
   return result;
}

/* The gralloc0 form: 32 bits, so no room for the no-AFBC bit (the blob
 * drops it too). The loader uses it only if ...Usage2 is missing. */
VKAPI_ATTR VkResult VKAPI_CALL
mali_GetSwapchainGrallocUsageANDROID(VkDevice _device, VkFormat format,
                                     VkImageUsageFlags imageUsage, int *grallocUsage)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   uint64_t consumer, producer;
   VkResult result = mali_wsi_gralloc_usage(mali_device_physical(dev), format, imageUsage,
                                            0, &consumer, &producer);
   if (result == VK_SUCCESS)
      *grallocUsage = (int)(consumer | producer);
   return result;
}

/* ---------------------------------------------------------------------- */
/* Swapchain images                                                        */

/*
 * What the loader handed over, for the log: the handle's counts and ints
 * (gralloc keeps format, size and usage in them, and the layout of the
 * buffer, AFBC or not), and the native buffer's own fields. Logged when a
 * bind fails, and once for the first buffer of the process.
 */
static void
log_native_buffer(const VkNativeBufferANDROID *nb, const struct mali_image *image, bool error)
{
   const native_handle_t *h = nb->handle;
   char ints[48 * 9 + 1] = "";
   char line[768];
   const int n = h->numInts < 48 ? h->numInts : 48;

   for (int i = 0; i < n; i++)
      snprintf(ints + strlen(ints), sizeof(ints) - strlen(ints), "%x ", h->data[h->numFds + i]);
   snprintf(line, sizeof(line),
            "malisx2: WSI: native buffer for a %ux%u image: stride %d, gralloc format %d, usage "
            "0x%x, usage3 0x%llx, handle version %d, %d fd(s), %d int(s) [%s%s]",
            image->vk.extent.width, image->vk.extent.height, nb->stride, nb->format,
            (unsigned)nb->usage, (unsigned long long)nb->usage3, h->version, h->numFds,
            h->numInts, ints, h->numInts > n ? "..." : "");
   if (error)
      mesa_loge("%s", line);
   else
      mesa_logi("%s", line);
}

VkResult
mali_android_bind_native_buffer(struct mali_device *dev, struct mali_image *image,
                                const VkNativeBufferANDROID *nb,
                                const VkAllocationCallbacks *alloc)
{
   static int logged_first;

   /* native_handle_t is its three counts and then the fds and ints, all
    * ints; mali_wsi.c reads it as that. */
   static_assert(sizeof(native_handle_t) == 3 * sizeof(int) &&
                    offsetof(native_handle_t, data) == 3 * sizeof(int),
                 "native_handle_t is three ints and then the data");

   if (!nb->handle)
      return wsi_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "native buffer without a dma-buf fd");

   /* Which fd is the buffer, and the stride when the gralloc does not
    * report one, are decided there: see mali_wsi.c. */
   const VkResult result =
      mali_wsi_image_bind_native_handle(dev, image, (const int *)nb->handle, nb->stride, alloc);
   if (result != VK_SUCCESS)
      log_native_buffer(nb, image, true);
   else if (p_atomic_cmpxchg(&logged_first, 0, 1) == 0)
      log_native_buffer(nb, image, false);
   return result;
}

/* ---------------------------------------------------------------------- */
/* Acquire and present                                                     */

VKAPI_ATTR VkResult VKAPI_CALL
mali_AcquireImageANDROID(VkDevice _device, VkImage image, int nativeFenceFd,
                         VkSemaphore semaphore, VkFence fence)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   return mali_wsi_acquire(dev, nativeFenceFd, semaphore, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_QueueSignalReleaseImageANDROID(VkQueue _queue, uint32_t waitSemaphoreCount,
                                    const VkSemaphore *pWaitSemaphores, VkImage image,
                                    int *pNativeFenceFd)
{
   VK_FROM_HANDLE(mali_queue, queue, _queue);
   return mali_wsi_release(queue, waitSemaphoreCount, pWaitSemaphores, pNativeFenceFd);
}
/* ---------------------------------------------------------------------- */
/* AHardwareBuffer import and export                                       */
/* (VK_ANDROID_external_memory_android_hardware_buffer)                    */

/*
 * A BLOB hardware buffer is a buffer's memory: its dma-buf imported as any
 * dma-buf (mali_device_memory.c). An emulator's guest RAM is one (hakuX
 * makes its 64 MiB an AHB and reads vertices and textures from it in
 * place; without the import it copied every draw's vertices, ~70,000 a
 * second). A buffer of an image format is a dedicated image's memory: the
 * image is laid out from the buffer, linear with gralloc's stride
 * (mali_wsi_ahb_image_layout) or AFBC when gralloc compressed it as this
 * driver would, and its dma-buf imported the same way. Other compressed
 * buffers, YUV and implementation-defined formats are refused. Export
 * allocates a buffer with gralloc's no-AFBC usage, as for swapchain
 * buffers, so it is one we can import.
 *
 * libnativewindow's functions are looked up, not linked: the driver links
 * nothing of Android's beyond libc and liblog.
 */
typedef void (*mali_ahb_describe_fn)(const AHardwareBuffer *, AHardwareBuffer_Desc *);
typedef const native_handle_t *(*mali_ahb_handle_fn)(const AHardwareBuffer *);
typedef int (*mali_ahb_allocate_fn)(const AHardwareBuffer_Desc *, AHardwareBuffer **);
typedef void (*mali_ahb_ref_fn)(AHardwareBuffer *);
static mali_ahb_describe_fn ahb_describe;
static mali_ahb_handle_fn ahb_handle;
static mali_ahb_allocate_fn ahb_allocate;
static mali_ahb_ref_fn ahb_acquire, ahb_release;

static void
ahb_lookup(void)
{
   void *lib = dlopen("libnativewindow.so", RTLD_NOW | RTLD_LOCAL);
   if (!lib)
      return;
   ahb_describe = (mali_ahb_describe_fn)dlsym(lib, "AHardwareBuffer_describe");
   ahb_handle = (mali_ahb_handle_fn)dlsym(lib, "AHardwareBuffer_getNativeHandle");
   ahb_allocate = (mali_ahb_allocate_fn)dlsym(lib, "AHardwareBuffer_allocate");
   ahb_acquire = (mali_ahb_ref_fn)dlsym(lib, "AHardwareBuffer_acquire");
   ahb_release = (mali_ahb_ref_fn)dlsym(lib, "AHardwareBuffer_release");
}

static VkResult
ahb_api(struct mali_device *dev)
{
   static util_once_flag once = UTIL_ONCE_FLAG_INIT;
   util_call_once(&once, ahb_lookup);
   if (!ahb_describe || !ahb_handle || !ahb_allocate || !ahb_acquire || !ahb_release)
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "libnativewindow's AHardwareBuffer functions not found");
   return VK_SUCCESS;
}

static void
ahb_desc(const struct AHardwareBuffer *ahb, struct mali_ahb_desc *d)
{
   AHardwareBuffer_Desc a = {0};
   ahb_describe((const AHardwareBuffer *)ahb, &a);
   *d = (struct mali_ahb_desc){
      .format = a.format,
      .width = a.width,
      .height = a.height,
      .layers = a.layers,
      .stride = a.stride,
      .usage = a.usage,
      .handle = (const int *)ahb_handle((const AHardwareBuffer *)ahb),
   };
}

/* The dma-buf fd of BLOB buffer ahb (owned by it) and its size. Which of
 * the handle's fds it is depends on the gralloc (MediaTek's first fd is
 * not the buffer): the one mali_ahb_handle_layout finds. */
static VkResult
ahb_blob(struct mali_device *dev, const struct mali_ahb_desc *d, int *fd, uint64_t *size)
{
   struct mali_ahb_layout l;
   mali_ahb_handle_layout(d, d->width, &l);
   if (l.fd < 0)
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "hardware buffer without a dma-buf fd");
   *fd = l.fd;
   const int64_t fd_size = mali_dmabuf_fd_size(*fd);
   *size = fd_size > 0 ? (uint64_t)fd_size : d->width;   /* a BLOB's width is its bytes */
   return VK_SUCCESS;
}

VkResult
mali_android_import_ahb(struct mali_device *dev, const struct AHardwareBuffer *ahb,
                        struct mali_image *image, int *fd, uint64_t *size)
{
   VkResult result = ahb_api(dev);
   if (result != VK_SUCCESS)
      return result;

   struct mali_ahb_desc d;
   ahb_desc(ahb, &d);
   int owned;
   if (d.format == MALI_AHB_FORMAT_BLOB) {
      if (image)
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "a BLOB hardware buffer cannot be an image's memory");
      result = ahb_blob(dev, &d, &owned, size);
   } else {
      if (!image)
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "a hardware buffer of format %u is importable only as the memory "
                          "of a dedicated image", d.format);
      result = mali_wsi_ahb_image_layout(dev, image, &d, &owned);
      if (result == VK_SUCCESS) {
         const int64_t fd_size = mali_dmabuf_fd_size(owned);
         *size = fd_size > 0 ? (uint64_t)fd_size : image->size;
      }
   }
   if (result != VK_SUCCESS)
      return result;
   *fd = fcntl(owned, F_DUPFD_CLOEXEC, 0);
   return *fd >= 0 ? VK_SUCCESS :
                     vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                               "cannot duplicate the hardware buffer's fd");
}

VkResult
mali_android_alloc_ahb(struct mali_device *dev, const struct mali_image *image, uint64_t size,
                       uint64_t cpu_read, struct AHardwareBuffer **out)
{
   struct mali_physical_device *pdev = mali_device_physical(dev);
   VkResult result = ahb_api(dev);
   if (result != VK_SUCCESS)
      return result;

   AHardwareBuffer_Desc a;
   if (image) {
      /* The usage equivalent to the image's (the spec's "AHardwareBuffer
       * Usage Equivalence"; gralloc refuses some combinations, such as R8
       * for sampling on the RG 476H, so nothing more is asked), plus the
       * no-AFBC bits of swapchain buffers: a linear buffer, which the
       * import takes. */
      uint64_t consumer, producer;
      const uint32_t format = mali_ahb_format(image->vk.format);
      if (!format || image->vk.image_type != VK_IMAGE_TYPE_2D || image->vk.mip_levels != 1 ||
          image->vk.samples != 1)
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "no hardware buffer for an image of format %d, type %d, %u level(s), "
                          "%u sample(s)", image->vk.format, image->vk.image_type,
                          image->vk.mip_levels, image->vk.samples);
      result = mali_wsi_gralloc_usage(pdev, image->vk.format, image->vk.usage,
                                      mali_wsi_swapchain_no_afbc(), &consumer,
                                      &producer);
      if (result != VK_SUCCESS)
         return result;
      const VkImageUsageFlags u = image->vk.usage;
      uint64_t usage = 0;
      if (u & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
         usage |= MALI_AHB_USAGE_GPU_SAMPLED_IMAGE;
      if (u & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
         usage |= MALI_AHB_USAGE_GPU_FRAMEBUFFER;
      if (u & VK_IMAGE_USAGE_STORAGE_BIT)
         usage |= MALI_AHB_USAGE_GPU_DATA_BUFFER;
      if (!usage)
         usage = MALI_AHB_USAGE_GPU_SAMPLED_IMAGE;
      /* consumer | producer is the no-AFBC bits and the two GPU bits. */
      usage |= (consumer | producer) &
               ~(MALI_AHB_USAGE_GPU_SAMPLED_IMAGE | MALI_AHB_USAGE_GPU_FRAMEBUFFER);
      a = (AHardwareBuffer_Desc){
         .width = image->vk.extent.width,
         .height = image->vk.extent.height,
         .layers = image->vk.array_layers,
         .format = format,
         .usage = usage,
      };
   } else {
      if (!size || size > UINT32_MAX)
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "no BLOB hardware buffer of %llu bytes", (unsigned long long)size);
      a = (AHardwareBuffer_Desc){
         .width = (uint32_t)size,
         .height = 1,
         .layers = 1,
         .format = MALI_AHB_FORMAT_BLOB,
         .usage = MALI_AHB_USAGE_GPU_DATA_BUFFER | cpu_read | MALI_AHB_USAGE_CPU_WRITE_OFTEN,
      };
   }
   *out = NULL;
   const int rc = ahb_allocate(&a, out);
   if (rc || !*out)
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "AHardwareBuffer_allocate of %ux%ux%u, format %u, usage 0x%llx: %d",
                       a.width, a.height, a.layers, a.format, (unsigned long long)a.usage, rc);
   return VK_SUCCESS;
}

void
mali_android_ahb_ref(struct AHardwareBuffer *ahb, bool acquire)
{
   /* Only called with a buffer that came through mali_android_import_ahb
    * or mali_android_alloc_ahb, so the functions were found. */
   if (acquire)
      ahb_acquire(ahb);
   else
      ahb_release(ahb);
}

/*
 * How gralloc's memory is cached follows from the CPU read usage.
 * READ_RARELY is uncached: the CPU and the GPU see each other's writes with
 * no maintenance, as the host-coherent memory type promises. READ_OFTEN is
 * cached, for the type the application flushes and invalidates.
 *
 * Only the dma-buf is kept: its fd and the import keep it alive, and one fd
 * per allocation is fewer than a hardware buffer's handle holds.
 */
VkResult
mali_android_alloc_placeable(struct mali_device *dev, uint64_t size, bool cached, int *fd)
{
   struct AHardwareBuffer *ahb;
   VkResult result =
      mali_android_alloc_ahb(dev, NULL, size,
                             cached ? MALI_AHB_USAGE_CPU_READ_OFTEN : MALI_AHB_USAGE_CPU_READ_RARELY,
                             &ahb);
   if (result == VK_SUCCESS) {
      uint64_t fd_size;
      result = mali_android_import_ahb(dev, ahb, NULL, fd, &fd_size);
      mali_android_ahb_ref(ahb, false);
   }
   /* The application gave us no handle to call invalid: to it this is an
    * ordinary allocation that failed. */
   return result == VK_SUCCESS ? VK_SUCCESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

static void
format_properties(VkFormat format, VkFormatFeatureFlags features, void *pnext)
{
   const VkComponentMapping identity = {
      VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
      VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
   };
   vk_foreach_struct(stype, ext, pnext) {
      switch (stype) {
      case VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID: {
         VkAndroidHardwareBufferFormatPropertiesANDROID *f = (void *)ext;
         f->format = format;
         f->externalFormat = format;     /* non-zero for an image buffer */
         f->formatFeatures = features;
         f->samplerYcbcrConversionComponents = identity;
         f->suggestedYcbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
         f->suggestedYcbcrRange = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
         f->suggestedXChromaOffset = VK_CHROMA_LOCATION_MIDPOINT;
         f->suggestedYChromaOffset = VK_CHROMA_LOCATION_MIDPOINT;
         break;
      }
      case VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_2_ANDROID: {
         VkAndroidHardwareBufferFormatProperties2ANDROID *f = (void *)ext;
         f->format = format;
         f->externalFormat = format;
         f->formatFeatures = features;
         f->samplerYcbcrConversionComponents = identity;
         f->suggestedYcbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
         f->suggestedYcbcrRange = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
         f->suggestedXChromaOffset = VK_CHROMA_LOCATION_MIDPOINT;
         f->suggestedYChromaOffset = VK_CHROMA_LOCATION_MIDPOINT;
         break;
      }
      default:
         vk_debug_ignored_stype(stype);
         break;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_GetAndroidHardwareBufferPropertiesANDROID(VkDevice _device,
                                               const struct AHardwareBuffer *buffer,
                                               VkAndroidHardwareBufferPropertiesANDROID *pProperties)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   struct mali_physical_device *pdev = mali_device_physical(dev);
   VkResult result = ahb_api(dev);
   if (result != VK_SUCCESS)
      return result;

   struct mali_ahb_desc d;
   ahb_desc(buffer, &d);
   uint64_t size;
   int fd;
   VkFormat format = VK_FORMAT_UNDEFINED;
   VkFormatFeatureFlags features = 0;
   if (d.format == MALI_AHB_FORMAT_BLOB) {
      result = ahb_blob(dev, &d, &fd, &size);
      if (result != VK_SUCCESS)
         return result;
   } else {
      /* What an import would do with it (mali_wsi_ahb_image_layout): a
       * buffer that is not importable says so here already. */
      format = mali_ahb_vk_format(d.format);
      if (!(d.usage & (MALI_AHB_USAGE_GPU_SAMPLED_IMAGE | MALI_AHB_USAGE_GPU_FRAMEBUFFER |
                       MALI_AHB_USAGE_GPU_DATA_BUFFER)))
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "hardware buffer of format %u, usage 0x%llx has no GPU usage",
                          d.format, (unsigned long long)d.usage);
      if (format == VK_FORMAT_UNDEFINED)
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "hardware buffer of format %u: not importable (YUV and "
                          "implementation-defined formats need VkExternalFormatANDROID and a "
                          "sampler Ycbcr conversion; depth and stencil are not supported)",
                          d.format);
      features = mali_format_image_features(pdev, format);
      if (!(features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "hardware buffer of format %u: format %d cannot be sampled here",
                          d.format, format);
      features |= VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT;
      const unsigned bpp = vk_format_get_blocksize(format);
      struct mali_ahb_layout l;
      mali_ahb_handle_layout(&d, (uint64_t)MAX2(d.stride, d.width) * bpp * d.height * d.layers,
                             &l);
      if (l.fd < 0 || (l.compressed && !l.afbc))
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "hardware buffer of %ux%u, format %u, usage 0x%llx: %s (%s, "
                          "modifiers 0x%x)", d.width, d.height, d.format,
                          (unsigned long long)d.usage,
                          l.fd < 0 ? "no dma-buf" : "compressed in a layout this driver "
                                                    "does not read",
                          l.name ? l.name : "handle not known", l.modifiers);
      const int64_t fd_size = mali_dmabuf_fd_size(l.fd);
      if (fd_size <= 0)
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "hardware buffer's dma-buf has no size");
      size = (uint64_t)fd_size;
   }
   pProperties->allocationSize = size;
   pProperties->memoryTypeBits = MALI_MEMORY_TYPES_HOST_VISIBLE;
   format_properties(format, features, pProperties->pNext);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_GetMemoryAndroidHardwareBufferANDROID(VkDevice _device,
                                           const VkMemoryGetAndroidHardwareBufferInfoANDROID *pInfo,
                                           struct AHardwareBuffer **pBuffer)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   VK_FROM_HANDLE(mali_device_memory, mem, pInfo->memory);

   *pBuffer = NULL;
   if (!mem->ahb)
      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "memory was not allocated for export as a hardware buffer");
   mali_android_ahb_ref(mem->ahb, true);
   *pBuffer = mem->ahb;
   return VK_SUCCESS;
}
