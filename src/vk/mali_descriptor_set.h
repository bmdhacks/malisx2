/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * Samplers, buffer views, descriptor pools and descriptor sets.
 *
 * A set is a run of 32-byte hardware descriptors in GPU memory, laid out
 * by its set layout (mali_descriptor_set_layout.h, panvk's layout). Every
 * descriptor is packed once, when the object it describes is created
 * (sampler, image view, buffer view); vkUpdateDescriptorSets only copies
 * those 32 bytes into the set, except for uniform and storage buffers,
 * whose Buffer descriptor is packed at the write. Dynamic buffers have no
 * slot: their address and range stay in the set's host memory and the
 * command buffer writes them, with the dynamic offset applied, into the
 * driver's resource table (table 0) at draw or dispatch time. v7 has no
 * resource tables: a dynamic uniform buffer goes into the stage's Uniform
 * Buffer table behind the regular ones, a dynamic storage buffer into the
 * stage's dynamic storage buffer table (mali_jm_desc_v7.c).
 *
 * Set memory is CPU-uncached and GPU read-only (the blob's descriptor pool
 * without dynamic bindings), so a CPU write needs no cache maintenance and
 * the GPU reads a set in place.
 */

#ifndef MALI_DESCRIPTOR_SET_H
#define MALI_DESCRIPTOR_SET_H

#include <stdint.h>

#include "util/bitset.h"
#include "util/u_math.h"
#include "util/vma.h"
#include "vk_buffer_view.h"
#include "vk_object.h"
#include "vk_sampler.h"

#include "kbase/kbase.h"

#include "mali_arch.h"
#include "mali_bo_pool.h"
#include "mali_descriptor_set_layout.h"

struct mali_device;

struct mali_sampler {
   struct vk_sampler vk;
   struct mali_hw_desc desc;    /* Sampler */
};

VK_DEFINE_NONDISP_HANDLE_CASTS(mali_sampler, vk.base, VkSampler,
                               VK_OBJECT_TYPE_SAMPLER)

struct mali_buffer_view {
   struct vk_buffer_view vk;
   /* Buffer, type Structure; on v7 a 1D Attribute Buffer and an Attribute
    * (Bifrost reads texel buffers as images). */
   struct mali_hw_desc desc;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(mali_buffer_view, vk.base, VkBufferView,
                               VK_OBJECT_TYPE_BUFFER_VIEW)

struct mali_descriptor_pool;

struct mali_descriptor_set {
   struct vk_object_base base;
   struct mali_descriptor_pool *pool;
   /* The pool holds a reference to it (mali_descriptor_pool.held), or the
    * set does when own_layout_ref is set. */
   const struct mali_descriptor_set_layout *layout;
   bool own_layout_ref;

   /* The set's slots: desc_count descriptors, the layout's (with the
    * variable-count binding at the count the set was allocated with:
    * mali_desc_set_slots). gpu and cpu are 0/NULL for a layout without
    * slots (dynamic buffers only, or empty). */
   uint32_t desc_count;
   union {
      /* v7: what null descriptors are written as (mali_device::v7_null). */
      const struct mali_v7_null_descs *v7_null;
      /* v9+: the size words of layout->ssbo_size_slots. Dispatches can
       * read these without fetching from uncached descriptor memory. */
      uint32_t ssbo_sizes[MALI_STATIC_SSBO_COUNT];
   };
   /* Elements of the layout's variable-count binding in this set, 0 if it
    * has none. */
   uint32_t variable_count;
   uint64_t gpu;
   void *cpu;
   /* The same slots in cached host memory, written along with cpu, for
    * the CPU to read: v7 builds a draw's descriptor tables from them
    * (mali_jm_desc_v7.c). Only v7 has it, and only for a set of a pool
    * that is not update-after-bind; NULL otherwise, and without slots. A
    * push descriptor set's cpu is already such a copy, and host is the
    * same pointer. */
   void *host;

   /* Dynamic uniform/storage buffers, by the index the layout gives them
    * (binding desc_idx + array element). */
   struct {
      uint64_t addr;
      uint64_t range;
      /* Bytes from addr to the end of the buffer: the size of the
       * descriptor of a dynamic uniform buffer whose shader adds the
       * dynamic offset itself (mali_shader_desc_info::dyn_unbaked_mask). */
      uint64_t room;
   } dyn_bufs[MALI_MAX_DYNAMIC_BUFFERS];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(mali_descriptor_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)

struct mali_descriptor_pool {
   struct vk_object_base base;

   /* All set memory: one kbase allocation, sub-allocated by a heap. No
    * allocation (gpu_va 0) when the pool holds only dynamic buffers. */
   struct mali_kbase_bo bo;
   struct util_vma_heap heap;
   uint64_t heap_size;
   /* The sets' host copies (mali_descriptor_set::host), heap_size bytes
    * at the same offsets as in bo. NULL on v9 and v11, and for a pool
    * created with the update-after-bind bit. */
   uint8_t *host;

   /* Descriptors of each type still available (mali_desc_type_index). */
   uint32_t avail[MALI_DESC_TYPE_COUNT];
   uint32_t size[MALI_DESC_TYPE_COUNT];

   /* Layouts the pool holds a reference to until it is destroyed, so that
    * allocating and freeing sets of them costs no reference count atomics
    * (ARMSX2 allocates sets per draw from a few layouts). */
   struct mali_descriptor_set_layout *held[8];
   uint32_t held_count;

   uint32_t max_sets;
   uint32_t live_sets;
   BITSET_WORD *free_sets;      /* bit i: sets[i] is free */
   struct mali_descriptor_set *sets;

   /* Created without FREE_DESCRIPTOR_SET_BIT: its sets go only with a
    * reset, so they are taken in order (sets[next], memory at bump) and
    * the heap is not used. hakuX allocates a set for most of its draws
    * (~30k a second on the Mali-G52) from such pools. */
   bool linear;
   uint32_t next;
   uint64_t bump;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(mali_descriptor_pool, base, VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)

/* Bytes of GPU memory the set occupies. */
static inline uint64_t
mali_descriptor_set_size(const struct mali_descriptor_set *set)
{
   return (uint64_t)set->desc_count * MALI_DESCRIPTOR_SIZE;
}

/* Where a dynamic buffer bound to nothing points: an address the GPU's
 * memory sink absorbs (panvk). */
#define MALI_NULL_BUFFER_ADDR (0x8ull << 60)

/*
 * v7: what a null descriptor (VK_EXT_robustness2 nullDescriptor) is. Bifrost
 * has no Null descriptor, so each kind gets a real descriptor whose reads
 * give zero and whose writes go nowhere that is read, built once per
 * device (mali_jm_queue.c device_init) in GPU memory laid out as below:
 *
 *  - tex: a 1x1 R8 linear 2D Texture with swizzle 0000, so every read and
 *    every sample is (0,0,0,0) whatever the texel holds, and
 *    MALI_V7_NULL_TEX_MARK set for the queries. Its surfaces (eight, one
 *    for each layer, face or sample index a shader can name) point at the
 *    zero bytes;
 *  - img: a storage image or texel buffer view, as the image table takes
 *    it (mali_jm_desc_v7.c set_to_table_img_copy, image branch): a 3D
 *    Linear Attribute Buffer at the sink bytes with texel size, row and
 *    slice stride 0, so every coordinate addresses the same 16 bytes, and
 *    an RGBA32UI format with component order 0000 folded into the stride
 *    word. A texel size of 0 is what the image queries test; the texel
 *    buffer size query (size / stride word) gives 0 because the stride
 *    word, holding the format, is larger than the size;
 *  - ubo: a Uniform Buffer descriptor of one 16-byte entry of zero bytes:
 *    the hardware reads anything past it as zero.
 *
 * A null storage buffer needs no memory: its slot is MALI_NULL_BUFFER_ADDR
 * with size 0 (as a null dynamic storage buffer already is). A null vertex
 * buffer's attributes get a constant-zero format in the draw
 * (mali_jm_cmd_draw_v7.c emit_attributes).
 */
#define MALI_V7_NULL_SURFACES 8
#define MALI_V7_NULL_SURFACE_SIZE 16   /* Surface With Stride */
#define MALI_V7_NULL_ZERO_OFFSET (MALI_V7_NULL_SURFACES * MALI_V7_NULL_SURFACE_SIZE)
#define MALI_V7_NULL_ZERO_SIZE 256
#define MALI_V7_NULL_SINK_OFFSET (MALI_V7_NULL_ZERO_OFFSET + MALI_V7_NULL_ZERO_SIZE)
#define MALI_V7_NULL_SINK_SIZE 256
#define MALI_V7_NULL_MEM_SIZE (MALI_V7_NULL_SINK_OFFSET + MALI_V7_NULL_SINK_SIZE)

struct mali_v7_null_descs {
   struct mali_hw_desc tex;
   struct mali_hw_desc img;
   struct mali_hw_desc ubo;
   /* The GPU address of the zero bytes, which nothing writes. */
   uint64_t zero;
   /* The memory: surfaces, zero bytes, sink bytes (from the device's
    * pipeline descriptor pool). */
   struct mali_bo_ref mem;
};

/* v7: makes and frees mali_device::v7_null (mali_descriptor_set.c), on a
 * device with nullDescriptor enabled; without it no null descriptor is
 * written and v7_null stays NULL. */
VkResult mali_v7_null_descs_init(struct mali_device *dev);
void mali_v7_null_descs_finish(struct mali_device *dev);

/*
 * v7: a storage buffer's set slot, and an entry of a stage's dynamic
 * storage buffer table (panvk_ssbo_addr): what the shader's
 * load_vulkan_descriptor reads (mali_nir_lower_descriptors_v7.c).
 */
struct mali_v7_ssbo_addr {
   uint64_t base_addr;
   uint32_t size;
   uint32_t zero[5];
};
static_assert(sizeof(struct mali_v7_ssbo_addr) == MALI_DESCRIPTOR_SIZE, "one slot");

/* The v7 storage buffer entry of range bytes at addr. The size is rounded
 * up to 4 bytes, as panvk's, and kept within its 32 bits. */
static inline struct mali_v7_ssbo_addr
mali_v7_ssbo_addr(uint64_t addr, uint64_t range)
{
   return (struct mali_v7_ssbo_addr){
      .base_addr = addr,
      .size = (uint32_t)MIN2(align64(range, 4), UINT32_MAX & ~3ull),
   };
}

/* The Entries of a v7 Uniform Buffer descriptor of range bytes: 16-byte
 * entries, at least one (the field is the count minus one) and at most
 * 4096: 64 KiB, this arch's maxUniformBufferRange. */
static inline uint32_t
mali_v7_ubo_entries(uint64_t range)
{
   return CLAMP(DIV_ROUND_UP(range, 16), 1, 1u << 12);
}

/* ---------------------------------------------------------------------- */
/* For the command buffer: what a bound set contributes to the shader
 * resource tables of a draw or dispatch. None of these touch the command
 * stream; they pack descriptors into memory the caller provides.        */

/* Size of one Resource entry of a resource table. */
#define MALI_RESOURCE_SIZE 16

/*
 * The Resource entry for a bound set (resource table set + 1): the set's
 * memory, Contains descriptors set, size in bytes. set may be NULL (an
 * unbound or unused set number): an empty entry. out: 16 bytes, 16-byte
 * aligned in a 64-byte aligned table. v9 and v11 only: v7 has no resource
 * tables.
 */
MALI_PER_ARCH_DECL(void, descriptor_set_pack_resource,
                   (const struct mali_descriptor_set *set, void *out));

/*
 * The Buffer descriptor for dynamic buffer idx of set with its dynamic
 * offset applied, for the driver table (table 0) slot the shader's
 * mali_shader_desc_info::dyn_bufs map names. Sizes are rounded up to 16
 * bytes for uniform buffers and 4 for storage buffers (panvk). out: 32
 * bytes. v9 and v11 only: v7 packs its dynamic buffers into the stage's
 * tables (mali_jm_desc_v7.c).
 */
MALI_PER_ARCH_DECL(void, descriptor_set_pack_dyn_buf,
                   (const struct mali_descriptor_set *set, uint32_t idx,
                    uint32_t dynamic_offset, void *out));

/*
 * The same slot for a dynamic uniform buffer whose shader adds the dynamic
 * offset from its FAU block: the buffer from the bound offset to its end,
 * so the descriptor does not change when only the dynamic offset does.
 * Robust buffer access allows a read anywhere inside the buffer.
 */
MALI_PER_ARCH_DECL(void, descriptor_set_pack_dyn_buf_base,
                   (const struct mali_descriptor_set *set, uint32_t idx, void *out));

/* The dummy sampler of the driver table, or on v7 of a stage's Sampler
 * table (texel fetches still name a sampler on Valhall and Bifrost). out:
 * 32 bytes. */
MALI_PER_ARCH_DECL(void, pack_dummy_sampler, (void *out));

/* ---------------------------------------------------------------------- */
/* For push descriptors (VK_KHR_push_descriptor, mali_cmd_state.c): the
 * same per-type packers vkUpdateDescriptorSets uses, for a set whose
 * memory the command buffer owns instead of a pool. */

/* Writes the slots set's own layout fixes (an inline uniform block's
 * self-referencing Buffer descriptor, a binding's immutable samplers).
 * Idempotent: safe to call again on a set a caller is not sure was
 * already initialized. set->layout, ->cpu and ->gpu must already be set. */
MALI_PER_ARCH_DECL(void, descriptor_set_init_fixed_slots,
                   (struct mali_descriptor_set *set));

/* Applies write_count writes to set, as vkUpdateDescriptorSets would; a
 * write's dstSet is ignored, as the spec has it for a push. */
MALI_PER_ARCH_DECL(void, descriptor_set_write,
                   (struct mali_descriptor_set *set, uint32_t write_count,
                    const VkWriteDescriptorSet *writes));

#endif
