/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * VkDevice and VkQueue. A device owns one kbase context (as the blob's
 * device context does). The queue group, its command-stream queues and
 * submission are mali_queue.c's.
 */

#include "mali_vk.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "c11/threads.h"
#include "util/log.h"

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_util.h"

#include "mali_cmd_gfx.h"
#include "mali_cmd_level.h"
#include "mali_queue.h"
#include "mali_measure.h"
#include "mali_waist.h"
#include "mali_compiler.h"
#include "vk_pipeline_cache.h"

#include "util/hash_table.h"
#include "util/stack_array.h"
#include "mali_image.h"
#include "mali_layout_check.h"
#include "mali_pipeline.h"

#ifndef __ANDROID__
#include "wsi_common.h"
#endif

/* ---------------------------------------------------------------------- */
/* Interned keys (mali_pipeline.h), shared by every arch's pipelines      */

struct key_entry {
   uint32_t id;
   uint32_t size;
   uint8_t data[];
};

static uint32_t
key_hash(const void *k)
{
   const struct key_entry *e = k;
   return _mesa_hash_data(e->data, e->size);
}

static bool
key_equal(const void *a, const void *b)
{
   const struct key_entry *x = a, *y = b;
   return x->size == y->size && !memcmp(x->data, y->data, x->size);
}

void
mali_device_keys_init(struct mali_device *dev)
{
   simple_mtx_init(&dev->keys.lock, mtx_plain);
   dev->keys.table = _mesa_hash_table_create(NULL, key_hash, key_equal);
   dev->keys.count = 0;
}

void
mali_device_keys_finish(struct mali_device *dev)
{
   if (!dev->keys.table)
      return;
   hash_table_foreach(dev->keys.table, e)
      free((void *)e->key);
   _mesa_hash_table_destroy(dev->keys.table, NULL);
   dev->keys.table = NULL;
   simple_mtx_destroy(&dev->keys.lock);
}

uint32_t
mali_device_intern_key(struct mali_device *dev, const void *data, size_t size)
{
   struct key_entry *k = malloc(sizeof(*k) + size);
   if (!k || !dev->keys.table) {
      free(k);
      return 0;
   }
   k->size = size;
   memcpy(k->data, data, size);

   simple_mtx_lock(&dev->keys.lock);
   uint32_t id = 0;
   struct hash_entry *e = _mesa_hash_table_search(dev->keys.table, k);
   if (e) {
      id = ((const struct key_entry *)e->key)->id;
      free(k);
   } else {
      k->id = ++dev->keys.count;
      if (_mesa_hash_table_insert(dev->keys.table, k, NULL)) {
         id = k->id;
      } else {
         dev->keys.count--;
         free(k);
      }
   }
   simple_mtx_unlock(&dev->keys.lock);
   return id;
}

/* ---------------------------------------------------------------------- */
/* Layout                                                                  */

/*
 * The structures this file and the rest of the code built once share with
 * the command-stream back half, as this build sees them: each build of
 * that back half (v10, v11 and v12) checks its own view against these when the
 * driver is linked (mali_layout_check.h, mali_cmd_buffer.c).
 */
static void __attribute__((used))
layout_define(void)
{
   MALI_LAYOUT_DEFINE(device_size, sizeof(struct mali_device));
   MALI_LAYOUT_DEFINE(device_csf, offsetof(struct mali_device, csf));
   MALI_LAYOUT_DEFINE(device_measure, offsetof(struct mali_device, measure));
   MALI_LAYOUT_DEFINE(queue_size, sizeof(struct mali_queue));
   MALI_LAYOUT_DEFINE(csf_device_size, sizeof(struct mali_csf_device));
   MALI_LAYOUT_DEFINE(csf_device_sb, offsetof(struct mali_csf_device, sb));
   MALI_LAYOUT_DEFINE(csf_device_queue, offsetof(struct mali_csf_device, queue));
   MALI_LAYOUT_DEFINE(csf_queue_size, sizeof(struct mali_csf_queue));
   MALI_LAYOUT_DEFINE(csf_queue_sync_mem, offsetof(struct mali_csf_queue, sync_mem));
   MALI_LAYOUT_DEFINE(cs_subqueue_ctx_size, sizeof(struct mali_cs_subqueue_ctx));
   MALI_LAYOUT_DEFINE(sync_size, sizeof(struct mali_sync));
   MALI_LAYOUT_DEFINE(image_size, sizeof(struct mali_image));
   MALI_LAYOUT_DEFINE(image_crc_header, offsetof(struct mali_image, crc_header));
   MALI_LAYOUT_DEFINE(measure_cmd_size, sizeof(struct mali_measure_cmd));
   MALI_LAYOUT_DEFINE(measure_region_size, sizeof(struct mali_measure_region));
}

/* ---------------------------------------------------------------------- */
/* Device loss (every back half)                                           */

/*
 * The runtime is told first (vk_device_set_lost, once), then waiters see
 * dev->lost: the runtime asserts that anything returning
 * VK_ERROR_DEVICE_LOST has already reported the loss.
 */
void
mali_device_set_lost(struct mali_device *dev, const char *fmt, ...)
{
   char msg[256];
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(msg, sizeof(msg), fmt, ap);
   va_end(ap);

   if (p_atomic_cmpxchg(&dev->lost_reported, 0, 1) == 0) {
      /* Always in the log, whatever the build (the runtime's own message
       * is debug-only). Device loss is never hidden. */
      mesa_loge("malisx2: device lost: %s", msg);
      vk_device_set_lost(&dev->vk, "%s", msg);
      mali_measure_event(dev, "device lost: %s", msg);
   }

   pthread_mutex_lock(&dev->lock);
   if (!dev->lost_msg[0])
      snprintf(dev->lost_msg, sizeof(dev->lost_msg), "%s", msg);
   dev->lost = true;
   pthread_cond_broadcast(&dev->cond);
   pthread_mutex_unlock(&dev->lock);
}

/* Frees the device's cached command-buffer slabs (both back halves fill
 * dev->free_slabs), the command-stream back half's WLS slabs and the TLS
 * buffers no command buffer owns (the queue is idle: retired ones are
 * done). */
static void
cmd_slabs_finish(struct mali_device *dev)
{
   list_for_each_entry_safe(struct mali_cmd_slab, s, &dev->free_slabs, link) {
      list_del(&s->link);
      mali_kbase_free(dev->kbase, &s->bo);
      free(s);
   }
   dev->free_slab_count = 0;
   list_for_each_entry_safe(struct mali_cmd_slab, s, &dev->free_wls_slabs, link) {
      list_del(&s->link);
      mali_kbase_free(dev->kbase, &s->bo);
      free(s);
   }
   dev->free_wls_slab_count = 0;
   for (unsigned k = 0; k <= MALI_TLS_CLASSES; k++) {
      struct list_head *l = k < MALI_TLS_CLASSES ? &dev->tls_free[k] : &dev->tls_retired;
      list_for_each_entry_safe(struct mali_tls_buf, b, l, link) {
         list_del(&b->link);
         mali_kbase_free(dev->kbase, &b->bo);
         free(b);
      }
      if (k < MALI_TLS_CLASSES)
         dev->tls_free_count[k] = 0;
   }
}

/*
 * Device state every frontend needs alike: the command-buffer slab
 * cache, internal shader caches, and the sync-object lock, condition and
 * device-loss state. Set up before the frontend's own
 * device-init (mali_csf_device_init or mali_jm's device_init) so that
 * state exists under either frontend, and torn down after it, since
 * nothing here depends on dev->csf.
 */
static void
device_fe_state_init(struct mali_device *dev)
{
   simple_mtx_init(&dev->slab_lock, mtx_plain);
   list_inithead(&dev->free_slabs);
   list_inithead(&dev->free_wls_slabs);
   for (unsigned k = 0; k < MALI_TLS_CLASSES; k++)
      list_inithead(&dev->tls_free[k]);
   list_inithead(&dev->tls_retired);
   simple_mtx_init(&dev->meta_lock, mtx_plain);
   mtx_init(&dev->meta_mtx, mtx_plain);
   cnd_init(&dev->meta_cond);

   pthread_condattr_t ca;
   pthread_condattr_init(&ca);
   pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
   pthread_cond_init(&dev->cond, &ca);
   pthread_condattr_destroy(&ca);
   pthread_mutex_init(&dev->lock, NULL);
}

#if MALI_WITH_POLY
static int
tess_warm_thread(void *data)
{
   struct mali_device *dev = data;
   const unsigned arch = mali_device_physical(dev)->arch;
   /* Triangles and quads, the domains of nearly every application. */
   static const unsigned domains[] = {2, 1, 0};
   for (unsigned i = 0; i < ARRAY_SIZE(domains) && !dev->tess_warm_cancel; i++)
      mali_csf_arch_dispatch(arch, meta_tess_warm, dev, domains[i]);
   return 0;
}
#endif

static void
device_fe_state_finish(struct mali_device *dev)
{
   if (dev->tess_warm_started) {
      dev->tess_warm_cancel = true;
      thrd_join(dev->tess_warm, NULL);
   }
   mali_arch_dispatch(mali_device_physical(dev)->arch, meta_finish, dev);
   cmd_slabs_finish(dev);

   pthread_cond_destroy(&dev->cond);
   pthread_mutex_destroy(&dev->lock);
   cnd_destroy(&dev->meta_cond);
   mtx_destroy(&dev->meta_mtx);
   simple_mtx_destroy(&dev->meta_lock);
   simple_mtx_destroy(&dev->slab_lock);
}

static VkResult
queue_init(struct mali_device *dev, struct mali_queue *queue,
           const VkDeviceQueueCreateInfo *info, uint32_t index)
{
   VkResult result = vk_queue_init(&queue->vk, &dev->vk, info, index);
   if (result != VK_SUCCESS)
      return result;
   /* CSF: the queue group, its rings and the tiler heap (mali_queue.c).
    * Job manager: the slot-order and submission state (mali_jm_queue.c). */
   const uint32_t arch = mali_device_physical(dev)->arch;
   const bool jm = mali_arch_is_jm(arch);
   result = jm ? mali_jm_arch_dispatch(arch, queue_init, dev, queue)
               : mali_csf_arch_dispatch(arch, csf_queue_init, dev, queue);
   if (result != VK_SUCCESS) {
      vk_queue_finish(&queue->vk);
      return result;
   }
   queue->vk.driver_submit = arch == 7    ? mali_v7_queue_submit
                             : arch == 9  ? mali_v9_queue_submit
                             : arch == 10 ? mali_v10_queue_submit
                             : arch == 12 ? mali_v12_queue_submit
                                          : mali_v11_queue_submit;
   return VK_SUCCESS;
}

static void
queue_finish(struct mali_device *dev, struct mali_queue *queue)
{
   if (queue->jm)
      mali_jm_arch_dispatch(mali_device_physical(dev)->arch, queue_finish, dev, queue);
   else
      mali_csf_arch_dispatch(mali_device_physical(dev)->arch, csf_queue_finish, dev, queue);
   vk_queue_finish(&queue->vk);
}

static void
device_destroy(struct mali_device *dev, const VkAllocationCallbacks *alloc)
{
   /* Job manager: no atom may still be running when its memory is freed
    * below (bounded wait; mali_jm.h). */
   if (dev->jm)
      mali_jm_arch_dispatch(mali_device_physical(dev)->arch, device_quiesce, dev);
   /* Reads the last results while the queue's done slots still exist. */
   mali_measure_finish(dev);
   for (uint32_t i = 0; i < dev->queue_count; i++)
      queue_finish(dev, &dev->queues[i]);
   /* Command-stream state: event thread (CSF-specific; mali_csf_device
    * itself), or the job-manager state. */
   if (dev->jm)
      mali_jm_arch_dispatch(mali_device_physical(dev)->arch, device_finish, dev);
   else
      mali_csf_arch_dispatch(mali_device_physical(dev)->arch, csf_device_finish, dev);
   /* Frontend-neutral device state: command memory, internal shaders
    * (their code lives in the pools below), the sync lock/condition. */
   device_fe_state_finish(dev);
   /* The cache holds shaders, which live in the pools. */
   if (dev->vk.mem_cache)
      vk_pipeline_cache_destroy(dev->vk.mem_cache, NULL);
   mali_device_keys_finish(dev);
   if (dev->kbase) {
      mali_event_pool_finish(dev);
      mali_bo_pool_finish(&dev->desc_pool);
      mali_bo_pool_finish(&dev->exec_pool);
      if (dev->poly_heap.size)
         mali_kbase_free(dev->kbase, &dev->poly_heap);
      if (dev->tess_records.size)
         mali_kbase_free(dev->kbase, &dev->tess_records);
   }
   mali_kbase_destroy(dev->kbase);
   vk_device_finish(&dev->vk);
   vk_free2(&dev->vk.physical->instance->alloc, alloc, dev);
}

/*
 * VK_TIME_DOMAIN_DEVICE for Mesa's calibrated-timestamp entry points: the
 * GPU system timestamp, the counter timestamp queries write (ticks of
 * timestampPeriod).
 *
 * On the Mali-G57 (job-manager kbase, Unisoc T820) and the Mali-G615 (CSF
 * kbase, Dimensity 8300) that counter is the SoC's system counter, which
 * the CPU reads as CNTVCT_EL0: every GET_CPU_GPU_TIMEINFO sample lies
 * between two CNTVCT_EL0 reads taken around the ioctl, also right after
 * the GPU powers up. The ioctl costs 31 us on the G57 and 1.5 us on the
 * G615, and with the GPU idle it first powers the GPU up: 5 ms on the G57,
 * 0.7 ms on the G615. Mesa's common code reports that whole time as the
 * calibration's maximum deviation. Reading CNTVCT_EL0 costs nanoseconds
 * and leaves the GPU asleep. timestamp_is_cntvct() checks the match once
 * per device; where it fails, the ioctl stays.
 */
#if defined(__aarch64__)
static inline uint64_t
read_cntvct(void)
{
   uint64_t v;
   __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v)::"memory");
   return v;
}
#endif

static bool
timestamp_is_cntvct(struct mali_kbase *kb)
{
#if defined(__aarch64__)
   /* The first sample's window may include the GPU's power-up; the second
    * one's is the bare ioctl. A counter that is not CNTVCT_EL0 but lands in
    * that window anyway is off by less than the ioctl's own deviation. */
   for (int i = 0; i < 2; i++) {
      uint64_t mono_ns, ts;
      const uint64_t before = read_cntvct();
      if (mali_kbase_timeinfo(kb, &mono_ns, &ts) != MALI_KBASE_SUCCESS)
         return false;
      const uint64_t after = read_cntvct();
      if (ts < before || ts > after)
         return false;
   }
   return true;
#else
   (void)kb;
   return false;
#endif
}

static VkResult
device_get_timestamp(struct vk_device *vk_dev, uint64_t *timestamp)
{
   struct mali_device *dev = container_of(vk_dev, struct mali_device, vk);
#if defined(__aarch64__)
   if (dev->timestamp_is_cntvct) {
      *timestamp = read_cntvct();
      return VK_SUCCESS;
   }
#endif
   uint64_t mono_ns;
   return mali_kbase_timeinfo(dev->kbase, &mono_ns, timestamp) == MALI_KBASE_SUCCESS ?
             VK_SUCCESS :
             VK_ERROR_DEVICE_LOST;
}

/* Mesa's lookup, and malisx2's own commands by name (mali_vk.h). Ours are
 * not in the dispatch table and have no level thunk: on a secondary command
 * buffer they set hints in that command buffer, which nothing reads, and
 * the draws replayed into the primary go without them. */
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
mali_GetDeviceProcAddr(VkDevice _device, const char *pName)
{
   VK_FROM_HANDLE(vk_device, device, _device);
   if (device && pName && !strcmp(pName, "vkCmdSetIndexRangeMALISX2")) {
      const struct mali_physical_device *pdev =
         container_of(device->physical, struct mali_physical_device, vk);
      return pdev->arch == 7 ? (PFN_vkVoidFunction)mali_v7_CmdSetIndexRangeMALISX2 : NULL;
   }
   if (device && pName && !strcmp(pName, "vkCmdSetDepthCullMALISX2")) {
      const struct mali_physical_device *pdev =
         container_of(device->physical, struct mali_physical_device, vk);
      return pdev->arch == 7 ? (PFN_vkVoidFunction)mali_v7_CmdSetDepthCullMALISX2 : NULL;
   }
   if (device && pName && !strcmp(pName, "vkCmdSetDepthCullBelowMALISX2")) {
      const struct mali_physical_device *pdev =
         container_of(device->physical, struct mali_physical_device, vk);
      return pdev->arch == 7 ? (PFN_vkVoidFunction)mali_v7_CmdSetDepthCullBelowMALISX2 : NULL;
   }
   if (device && pName && !strcmp(pName, "vkCmdDrawRunARMSX2")) {
      const struct mali_physical_device *pdev =
         container_of(device->physical, struct mali_physical_device, vk);
      switch (pdev->arch) {
      case 9:
         return (PFN_vkVoidFunction)mali_v9_CmdDrawRunARMSX2;
      case 10:
         return (PFN_vkVoidFunction)mali_v10_CmdDrawRunARMSX2;
      case 11:
         return (PFN_vkVoidFunction)mali_v11_CmdDrawRunARMSX2;
      case 12:
         return (PFN_vkVoidFunction)mali_v12_CmdDrawRunARMSX2;
      default:
         return NULL;
      }
   }
   return vk_device_get_proc_addr(device, pName);
}

VKAPI_ATTR VkResult VKAPI_CALL
mali_CreateDevice(VkPhysicalDevice physicalDevice,
                  const VkDeviceCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator,
                  VkDevice *pDevice)
{
   VK_FROM_HANDLE(mali_physical_device, pdev, physicalDevice);
   struct mali_instance *instance =
      container_of(pdev->vk.instance, struct mali_instance, vk);
   VkResult result;

   struct mali_device *dev =
      vk_zalloc2(&instance->vk.alloc, pAllocator, sizeof(*dev), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!dev)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /*
    * Four layers, first match wins: the device's own arch (mali_v7_*,
    * mali_v9_*, mali_v10_*, mali_v11_* or mali_v12_*, MALI_PER_ARCH in the per-arch and
    * command-stream files), then our arch-independent entry points, then
    * Mesa's common entry points (added by vk_device_init), then the waist
    * stubs. Only the first layer depends on pdev->arch; everything below
    * it is the same table regardless of which GPU this is.
    */
   struct vk_device_dispatch_table dispatch;
   vk_device_dispatch_table_from_entrypoints(
      &dispatch,
      pdev->arch == 7    ? &mali_v7_device_entrypoints
      : pdev->arch == 9  ? &mali_v9_device_entrypoints
      : pdev->arch == 10 ? &mali_v10_device_entrypoints
      : pdev->arch == 12 ? &mali_v12_device_entrypoints
                         : &mali_v11_device_entrypoints,
      true);
   vk_device_dispatch_table_from_entrypoints(&dispatch, &mali_device_entrypoints, false);
#ifndef __ANDROID__
   /* The swapchain and present side of the shared WSI (VK_KHR_display). */
   vk_device_dispatch_table_from_entrypoints(&dispatch, &wsi_device_entrypoints, false);
#endif
   /* Secondary command buffers. dev->cmd_dispatch is the table above with
    * Mesa's common layer and the waist stubs under it, as vk_device_init
    * builds dev->vk.dispatch_table: the functions a primary command buffer
    * runs, and what vk_common_CmdExecuteCommands replays a secondary's
    * vk_cmd_queue into. The device table takes, for each vkCmd* command,
    * the thunk that records the call into the queue for a secondary and
    * calls the cmd_dispatch function directly for a primary
    * (mali_cmd_level.h). */
   dev->cmd_dispatch = dispatch;
   vk_device_dispatch_table_from_entrypoints(&dev->cmd_dispatch, &vk_common_device_entrypoints,
                                             false);
   vk_device_dispatch_table_from_entrypoints(&dev->cmd_dispatch, &mali_waist_device_entrypoints,
                                             false);
   mali_cmd_level_dispatch(&dispatch, &dev->cmd_dispatch);

   /* On v7 VK_MALISX2_descriptor_indexing is VK_EXT_descriptor_indexing to
    * Mesa's runtime, which supports only the latter where the former is
    * offered (mali_EnumerateDeviceExtensionProperties). The EXT itself is
    * not offered there, so it cannot be enabled by name. v9 and v11 offer
    * the EXT under its own name, and malisx2's name is unknown to them. */
   VkDeviceCreateInfo create_info = *pCreateInfo;
   STACK_ARRAY(const char *, ext_names, pCreateInfo->enabledExtensionCount);
   if (!ext_names) {
      vk_free2(&instance->vk.alloc, pAllocator, dev);
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; i++) {
      const char *name = pCreateInfo->ppEnabledExtensionNames[i];
      if (mali_descriptor_indexing_renamed(pdev->arch)) {
         if (!strcmp(name, VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME)) {
            STACK_ARRAY_FINISH(ext_names);
            vk_free2(&instance->vk.alloc, pAllocator, dev);
            return vk_errorf(pdev, VK_ERROR_EXTENSION_NOT_PRESENT, "%s not supported", name);
         }
         if (!strcmp(name, VK_MALISX2_DESCRIPTOR_INDEXING_EXTENSION_NAME))
            name = VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME;
      }
      ext_names[i] = name;
   }
   create_info.ppEnabledExtensionNames = ext_names;

   /* Checks the extension names and the requested features against what
    * the physical device reports (VK_ERROR_EXTENSION_NOT_PRESENT /
    * VK_ERROR_FEATURE_NOT_PRESENT). */
   result = vk_device_init(&dev->vk, &pdev->vk, &dispatch, &create_info, pAllocator);
   STACK_ARRAY_FINISH(ext_names);
   if (result != VK_SUCCESS) {
      vk_free2(&instance->vk.alloc, pAllocator, dev);
      return result;
   }
   vk_device_dispatch_table_from_entrypoints(&dev->vk.dispatch_table,
                                             &mali_waist_device_entrypoints, false);
   dev->vk.command_dispatch_table = &dev->cmd_dispatch;
   mali_cpuprof_install(&dev->vk.dispatch_table);

   /* The queue requests are checked before the kernel is touched. One
    * family, MALI_QUEUE_COUNT queues, no protected queues. */
   for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      const VkDeviceQueueCreateInfo *q = &pCreateInfo->pQueueCreateInfos[i];
      if (q->queueFamilyIndex != 0 ||
          q->queueCount > MALI_QUEUE_COUNT - dev->queue_count ||
          (q->flags & VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT)) {
         result = vk_errorf(pdev, VK_ERROR_INITIALIZATION_FAILED,
                            "unsupported queue request: family %u, %u queues, flags 0x%x",
                            q->queueFamilyIndex, q->queueCount, q->flags);
         vk_device_finish(&dev->vk);
         vk_free2(&instance->vk.alloc, pAllocator, dev);
         return result;
      }
      dev->queue_count += q->queueCount;
   }
   dev->queue_count = 0;

   /*
    * The device's kbase context. The blob creates it with its memory
    * pools, shader program pool and blend-shader cache; those come with
    * our own memory and pipeline handling. No window system is involved.
    */
   const struct mali_kbase_create_info kinfo = {
      .device_path = pdev->path,
      .backend = instance->kbase_backend,
      .log = mali_kbase_log_to_vk,
   };
   enum mali_kbase_result kr = mali_kbase_create(&kinfo, &dev->kbase);
   if (kr != MALI_KBASE_SUCCESS) {
      result = vk_errorf(pdev,
                         kr == MALI_KBASE_ERROR_OUT_OF_HOST_MEMORY ?
                            VK_ERROR_OUT_OF_HOST_MEMORY :
                            VK_ERROR_INITIALIZATION_FAILED,
                         "cannot open %s: %s", pdev->path, mali_kbase_result_str(kr));
      vk_device_finish(&dev->vk);
      vk_free2(&instance->vk.alloc, pAllocator, dev);
      return result;
   }
   dev->vk.get_timestamp = device_get_timestamp;
   if (dev->vk.enabled_extensions.KHR_calibrated_timestamps ||
       dev->vk.enabled_extensions.EXT_calibrated_timestamps) {
      dev->timestamp_is_cntvct = timestamp_is_cntvct(dev->kbase);
      /* No "malisx2:" prefix: this is information, not a warning. */
      if (!dev->timestamp_is_cntvct)
         mesa_logi("malisx2 GPU timestamps are not the CPU's CNTVCT_EL0: calibrated "
                   "timestamps read them through the kernel");
   }
   if (dev->kbase->frontend == MALI_KBASE_FRONTEND_JM) {
      /* No "malisx2:" prefix: this is information, not a warning. */
      char layout[192];
      mesa_logi("malisx2 job-manager kernel UK %u.%u (proposed %u.%u); atom layout: %s",
                dev->kbase->uk_major, dev->kbase->uk_minor, KB_JM_UK_VERSION_MAJOR,
                KB_JM_UK_VERSION_MINOR,
                mali_kbase_jm_atom_layout_str(dev->kbase, layout, sizeof(layout)));
      if (dev->kbase->jm_no_jit)
         mesa_logi("malisx2 job-manager context without a JIT zone: the kernel refused "
                   "MEM_JIT_INIT (GPU MMU VA %u bits)", dev->kbase->props.va_bits);
   } else {
      mesa_logi("malisx2 command-stream kernel UK %u.%u (proposed %u.%u)",
                dev->kbase->uk_major, dev->kbase->uk_minor, KB_UK_VERSION_MAJOR,
                KB_UK_VERSION_MINOR);
   }

   /* Shaders: kraid must be the compiler on v9 and v11 (v7 compiles
    * through Mesa's Bifrost backend), code goes to the executable zone,
    * and pipelines created without a VkPipelineCache still share
    * identical shaders through the device's own in-memory cache. */
   mali_bo_pool_init_exec(&dev->exec_pool, dev->kbase);
   mali_bo_pool_init_desc(&dev->desc_pool, dev->kbase);
   mali_event_pool_init(dev);
   mali_device_keys_init(dev);
   /* Frontend-neutral device state: every path below this point that can
    * fail calls device_destroy, which tears this down again, so it must
    * exist before the first of them. */
   device_fe_state_init(dev);
   if (mali_compiler_init(pdev->props.gpu_id) != MALI_COMPILE_OK) {
      result = vk_errorf(pdev, VK_ERROR_INITIALIZATION_FAILED,
                         "the shader compiler is not configured for kraid");
      device_destroy(dev, pAllocator);
      return result;
   }
   /* Command buffers and the queue's shared state: the frontend the
    * physical device's arch has (CSF on v10, v11 and v12, the job manager on v7
    * and v9). */
   if (pdev->arch == 7) {
      dev->vk.command_buffer_ops = &mali_v7_cmd_buffer_ops;
      result = mali_v7_device_init(dev);
   } else if (pdev->arch == 9) {
      dev->vk.command_buffer_ops = &mali_v9_cmd_buffer_ops;
      result = mali_v9_device_init(dev);
   } else if (pdev->arch == 10) {
      dev->vk.command_buffer_ops = &mali_v10_cmd_buffer_ops;
      result = mali_v10_csf_device_init(dev);
   } else if (pdev->arch == 11) {
      dev->vk.command_buffer_ops = &mali_v11_cmd_buffer_ops;
      result = mali_v11_csf_device_init(dev);
   } else {
      dev->vk.command_buffer_ops = &mali_v12_cmd_buffer_ops;
      result = mali_v12_csf_device_init(dev);
   }
   if (result != VK_SUCCESS) {
      device_destroy(dev, pAllocator);
      return result;
   }
   /* Timing and capture, when MALISX2_MEASURE asks for them. */
   mali_measure_init(dev);

   const struct vk_pipeline_cache_create_info mem_cache_info = {
      .weak_ref = true,
      .skip_disk_cache = true,
   };
   dev->vk.mem_cache = vk_pipeline_cache_create(&dev->vk, &mem_cache_info, NULL);
   if (!dev->vk.mem_cache) {
      device_destroy(dev, pAllocator);
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      const VkDeviceQueueCreateInfo *q = &pCreateInfo->pQueueCreateInfos[i];
      for (uint32_t j = 0; j < q->queueCount; j++) {
         result = queue_init(dev, &dev->queues[dev->queue_count], q, j);
         if (result != VK_SUCCESS) {
            device_destroy(dev, pAllocator);
            return result;
         }
         dev->queue_count++;
      }
   }

#if MALI_WITH_POLY
   if (mali_arch_is_csf(pdev->arch) && dev->vk.enabled_features.tessellationShader)
      dev->tess_warm_started =
         thrd_create(&dev->tess_warm, tess_warm_thread, dev) == thrd_success;
#endif

   *pDevice = mali_device_to_handle(dev);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
mali_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(mali_device, dev, _device);

   if (!dev)
      return;
   device_destroy(dev, pAllocator);
}

/*
 * VK_EXT_device_fault. The description is the message the device was lost
 * with; the address and vendor records come from the first fault the
 * kernel described (mali_device_record_fault). Both are kept after they
 * are read. No vendor binary.
 */
VKAPI_ATTR VkResult VKAPI_CALL
mali_GetDeviceFaultInfoEXT(VkDevice _device, VkDeviceFaultCountsEXT *pFaultCounts,
                           VkDeviceFaultInfoEXT *pFaultInfo)
{
   VK_FROM_HANDLE(mali_device, dev, _device);

   pthread_mutex_lock(&dev->lock);
   const struct mali_device_fault f = dev->fault;
   char desc[VK_MAX_DESCRIPTION_SIZE];
   snprintf(desc, sizeof(desc), "%s", dev->lost_msg[0] ? dev->lost_msg : "no device fault");
   pthread_mutex_unlock(&dev->lock);

   const uint32_t naddr = f.valid && f.address_type != VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT;
   const uint32_t nvendor = f.valid;

   pFaultCounts->vendorBinarySize = 0;
   if (!pFaultInfo) {
      pFaultCounts->addressInfoCount = naddr;
      pFaultCounts->vendorInfoCount = nvendor;
      return VK_SUCCESS;
   }

   VkResult result = VK_SUCCESS;
   memcpy(pFaultInfo->description, desc, sizeof(desc));

   uint32_t n = pFaultInfo->pAddressInfos ? MIN2(pFaultCounts->addressInfoCount, naddr) : 0;
   if (n) {
      pFaultInfo->pAddressInfos[0] = (VkDeviceFaultAddressInfoEXT){
         .addressType = f.address_type,
         .reportedAddress = f.address,
         .addressPrecision = 1,
      };
   }
   if (n < naddr)
      result = VK_INCOMPLETE;
   pFaultCounts->addressInfoCount = n;

   n = pFaultInfo->pVendorInfos ? MIN2(pFaultCounts->vendorInfoCount, nvendor) : 0;
   if (n) {
      VkDeviceFaultVendorInfoEXT *v = &pFaultInfo->pVendorInfos[0];
      memset(v, 0, sizeof(*v));
      snprintf(v->description, sizeof(v->description), "%s", f.what);
      v->vendorFaultCode = f.code;
      v->vendorFaultData = f.data;
   }
   if (n < nvendor)
      result = VK_INCOMPLETE;
   pFaultCounts->vendorInfoCount = n;

   return result;
}
