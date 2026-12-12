/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * vkCreateGraphicsPipelines, vkCreateComputePipelines and pipeline
 * destruction.
 *
 * Mesa's runtime has a generic pipeline implementation (vk_pipeline.c,
 * which panvk uses) built on per-shader objects; we use its pieces
 * (SPIR-V to NIR for a stage, stage hashing, robustness, the pipeline
 * cache, graphics state parsing) but create the pipeline objects ourselves,
 * because a pipeline here bakes hardware words at creation, as the blob
 * does, and ARMSX2 needs only vertex + fragment and compute pipelines
 * without libraries.
 *
 * Shaders are cached per stage. Keys:
 *   vertex   = BLAKE3("vs", stage, layout, view mask, the generic varyings
 *              the fragment shader reads, its noperspective mask)
 *   fragment = BLAKE3("fs", stage, layout, vertex stage, the state the
 *              fragment lowering reads)
 *   compute  = BLAKE3("cs", stage, layout)
 * and for the fragment shader that only clips (clip_fs_compile),
 *   BLAKE3("mali-v7-clip-fs", "mali-v9-clip-fs" or "mali-v11-clip-fs", the
 *          vertex shader's varying layout, the state the fragment lowering
 *          reads)
 * "stage" is the runtime's hash of the stage create info (SPIR-V, entry
 * point, specialization, flags, robustness). The fragment shader is
 * compiled against the vertex shader's varying layout, so its key includes
 * the vertex stage. The vertex shader is specialized on which generic
 * varyings the fragment shader reads (strip_unused_outputs) and on which of
 * them it interpolates without perspective (the vertex shader multiplies
 * those by W), so its key includes both masks. A geometry or tessellation
 * pipeline's shaders are one set under one key, which includes the
 * noperspective mask for the same reason. Every vertex shader is compiled
 * with its fragment shader known: there are no pipeline libraries or shader
 * objects, and a pipeline without a fragment shader has no generic outputs
 * (mask 0).
 */

#ifndef PAN_ARCH
#error "mali_pipeline.c is built per arch: PAN_ARCH must be set"
#endif

#include "mali_blend.h"
#include "mali_pipeline.h"
#if PAN_ARCH >= 10
#include "mali_cmd_buffer.h"
#else
#include "mali_jm.h"
#endif
#include "mali_vk.h"

#include "mali_arch.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_alloc.h"
#include "compiler/spirv/nir_spirv.h"
#include "vk_command_buffer.h"
#include "vk_log.h"
#include "vk_shader_module.h"
#include "vk_util.h"

#include "panfrost/compiler/pan_nir.h"
#include "util/hash_table.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "util/shader_stats.h"

#include "mali_compiler.h"
#include "mali_measure.h"
#include "mali_tess_pattern.h"
#include "poly/tessellator.h"

/* ---------------------------------------------------------------------- */
/* Destruction and bind                                                    */

struct mali_graphics_pipeline_library;

static void
graphics_pipeline_destroy(struct vk_device *vk_dev, struct vk_pipeline *vk_pipeline,
                          const VkAllocationCallbacks *alloc)
{
   struct mali_device *dev = container_of(vk_dev, struct mali_device, vk);
   struct mali_graphics_pipeline *p = mali_graphics_pipeline(vk_pipeline);

   MALI_PER_ARCH(shader_unref)(dev, p->vs);
   MALI_PER_ARCH(shader_unref)(dev, p->fs);
#if MALI_WITH_POLY && PAN_ARCH >= 10
   if (p->gs) {
      MALI_PER_ARCH(gs_shaders_unref)(dev, p->gs);
      vk_free(&dev->vk.alloc, p->gs);
   }
   if (p->tess) {
      MALI_PER_ARCH(tess_shaders_unref)(dev, p->tess);
      vk_free(&dev->vk.alloc, p->tess);
   }
   if (p->tess_pattern) {
      mali_tess_pattern_finish(p->tess_pattern);
      vk_free(&dev->vk.alloc, p->tess_pattern);
   }
#endif
   if (p->zsd_mem.size)
      mali_bo_pool_free(&dev->desc_pool, &p->zsd_mem);
   if (p->base.layout)
      vk_pipeline_layout_unref(vk_dev, p->base.layout);
   vk_pipeline_free(vk_dev, alloc, vk_pipeline);
}

static void
compute_pipeline_destroy(struct vk_device *vk_dev, struct vk_pipeline *vk_pipeline,
                         const VkAllocationCallbacks *alloc)
{
   struct mali_device *dev = container_of(vk_dev, struct mali_device, vk);
   struct mali_compute_pipeline *p = mali_compute_pipeline(vk_pipeline);

   MALI_PER_ARCH(shader_unref)(dev, p->cs);
   if (p->base.layout)
      vk_pipeline_layout_unref(vk_dev, p->base.layout);
   vk_pipeline_free(vk_dev, alloc, vk_pipeline);
}

/* The pipeline ops' bind (the runtime's vkCmdBindPipeline would call it;
 * the per-arch CmdBindPipeline entry point replaces that). The
 * dynamic-state part of a graphics bind is mali_cmd_bind_graphics'. */
static void
pipeline_cmd_bind(struct vk_command_buffer *cmd, struct vk_pipeline *pipeline)
{
   MALI_PER_ARCH(cmd_bind_pipeline)(container_of(cmd, struct mali_cmd_buffer, vk), pipeline);
}

/* ---------------------------------------------------------------------- */
/* VK_KHR_pipeline_executable_properties                                   */

/* One executable per compiled program: the vertex shader (and its IDVS
 * varying shader, a separate program), the fragment shader, the compute
 * shader. On v10 and later a geometry or tessellation pipeline runs more
 * programs (struct mali_gs_shaders, struct mali_tess_shaders): each is an
 * executable of the stage it carries out, and the program that runs two
 * stages at once (the vertex shader fused into the next one) lists both. */
#define MALI_MAX_EXECUTABLES 7

struct mali_executable {
   const struct mali_shader *s;
   bool vary;
   VkShaderStageFlags stages;
   const char *name;
};

static void
add_executable(struct mali_executable *out, uint32_t *n, const struct mali_shader *s,
               VkShaderStageFlags stages, const char *name)
{
   if (!s)
      return;
   out[(*n)++] = (struct mali_executable){s, false, stages, name};
   if (s->stage == MESA_SHADER_VERTEX && s->info.vs.secondary_enable)
      out[(*n)++] = (struct mali_executable){s, true, stages, name};
}

static uint32_t
pipeline_executables(struct vk_pipeline *vp, struct mali_executable out[MALI_MAX_EXECUTABLES])
{
   uint32_t n = 0;
   if (vp->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
      add_executable(out, &n, mali_compute_pipeline(vp)->cs, VK_SHADER_STAGE_COMPUTE_BIT,
                     "Compute shader");
      return n;
   }
   const struct mali_graphics_pipeline *p = mali_graphics_pipeline(vp);
#if MALI_WITH_POLY && PAN_ARCH >= 10
   if (p->gs) {
      const VkShaderStageFlags fused = p->gs->sw_vs ? 0 : VK_SHADER_STAGE_VERTEX_BIT;
      if (p->tess) {
         /* Tessellation with a geometry shader: the evaluation shader is
          * the geometry shader's input stage. */
         const VkShaderStageFlags tfused = p->tess->sw_vs ? 0 : VK_SHADER_STAGE_VERTEX_BIT;
         add_executable(out, &n, p->tess->sw_vs, VK_SHADER_STAGE_VERTEX_BIT, "Vertex shader");
         add_executable(out, &n, p->tess->tcs, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | tfused,
                        "Tessellation control shader");
         add_executable(out, &n, p->gs->sw_vs, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                        "Tessellation evaluation shader");
      } else {
         add_executable(out, &n, p->gs->sw_vs, VK_SHADER_STAGE_VERTEX_BIT, "Vertex shader");
      }
      add_executable(out, &n, p->gs->main, VK_SHADER_STAGE_GEOMETRY_BIT | fused,
                     "Geometry shader");
      add_executable(out, &n, p->gs->count, VK_SHADER_STAGE_GEOMETRY_BIT | fused,
                     "Geometry shader (counts)");
      add_executable(out, &n, p->vs, VK_SHADER_STAGE_GEOMETRY_BIT | fused,
                     "Geometry shader (rasterization)");
   } else if (p->tess) {
      const VkShaderStageFlags fused = p->tess->sw_vs ? 0 : VK_SHADER_STAGE_VERTEX_BIT;
      add_executable(out, &n, p->tess->sw_vs, VK_SHADER_STAGE_VERTEX_BIT, "Vertex shader");
      add_executable(out, &n, p->tess->tcs, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | fused,
                     "Tessellation control shader");
      add_executable(out, &n, p->vs, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                     "Tessellation evaluation shader");
   } else
#endif
      add_executable(out, &n, p->vs, VK_SHADER_STAGE_VERTEX_BIT, "Vertex shader");
   add_executable(out, &n, p->fs, VK_SHADER_STAGE_FRAGMENT_BIT, "Fragment shader");
   assert(n <= MALI_MAX_EXECUTABLES);
   return n;
}

static VkResult
pipeline_get_executable_properties(struct vk_device *vk_dev, struct vk_pipeline *vp,
                                   uint32_t *executable_count,
                                   VkPipelineExecutablePropertiesKHR *properties)
{
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);
   struct mali_executable exe[MALI_MAX_EXECUTABLES];
   const uint32_t n = pipeline_executables(vp, exe);
   for (uint32_t i = 0; i < n; i++) {
      vk_outarray_append_typed(VkPipelineExecutablePropertiesKHR, &out, props) {
         props->stages = exe[i].stages;
         props->subgroupSize = vk_dev->physical->properties.subgroupSize;
         if (exe[i].vary) {
            VK_COPY_STR(props->name, "Vertex shader (varyings)");
            VK_COPY_STR(props->description, "IDVS varying shader of the vertex stage");
         } else {
            VK_COPY_STR(props->name, exe[i].name);
            VK_COPY_STR(props->description,
                        exe[i].s->stage == MESA_SHADER_VERTEX &&
                              exe[i].s->info.vs.secondary_enable
                           ? "IDVS position shader of the vertex stage"
                           : exe[i].name);
         }
      }
   }
   return vk_outarray_status(&out);
}

static VkResult
pipeline_get_executable_statistics(struct vk_device *vk_dev, struct vk_pipeline *vp,
                                   uint32_t executable_index, uint32_t *statistic_count,
                                   VkPipelineExecutableStatisticKHR *statistics)
{
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableStatisticKHR, out, statistics,
                          statistic_count);
   struct mali_executable exe[MALI_MAX_EXECUTABLES];
   const uint32_t n = pipeline_executables(vp, exe);
   if (executable_index >= n)
      return vk_outarray_status(&out);
   const struct pan_stats *stats = exe[executable_index].vary
                                      ? &exe[executable_index].s->info.stats_idvs_varying
                                      : &exe[executable_index].s->info.stats;
   /* Bifrost's from Mesa's Bifrost backend (v7), Valhall's from kraid. */
   if (stats->isa == PAN_STAT_BIFROST)
      vk_add_bifrost_stats(out, &stats->bifrost);
   else if (stats->isa == PAN_STAT_VALHALL)
      vk_add_valhall_stats(out, &stats->valhall);
   return vk_outarray_status(&out);
}

static VkResult
pipeline_get_internal_representations(
   struct vk_device *vk_dev, struct vk_pipeline *vp, uint32_t executable_index,
   uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   *internal_representation_count = 0;
   return VK_SUCCESS;
}

static const struct vk_pipeline_ops graphics_pipeline_ops = {
   .destroy = graphics_pipeline_destroy,
   .get_executable_properties = pipeline_get_executable_properties,
   .get_executable_statistics = pipeline_get_executable_statistics,
   .get_internal_representations = pipeline_get_internal_representations,
   .cmd_bind = pipeline_cmd_bind,
};

struct mali_lib_stage {
   VkShaderStageFlagBits stage;
   struct vk_pipeline_robustness_state rs;
   blake3_hash stage_hash;
   nir_shader *nir;
   struct mali_shader *shader;
   bool has_fs_link;
   uint64_t fs_reads;
   uint32_t fs_noperspective;
};

struct mali_graphics_pipeline_library {
   struct mali_pipeline base;
   VkGraphicsPipelineLibraryFlagsEXT lib_flags;
   struct vk_graphics_pipeline_state state;
   void *state_mem;
   uint32_t stage_count;
   struct mali_lib_stage stages[5];
};

static inline struct mali_graphics_pipeline_library *
mali_graphics_pipeline_library(struct vk_pipeline *p)
{
   assert(p->bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS);
   return container_of(p, struct mali_graphics_pipeline_library, base.vk);
}

static void
graphics_pipeline_library_destroy(struct vk_device *vk_dev, struct vk_pipeline *vk_pipeline,
                                  const VkAllocationCallbacks *alloc)
{
   struct mali_device *dev = container_of(vk_dev, struct mali_device, vk);
   struct mali_graphics_pipeline_library *lib = mali_graphics_pipeline_library(vk_pipeline);

   for (uint32_t i = 0; i < lib->stage_count; i++) {
      ralloc_free(lib->stages[i].nir);
      MALI_PER_ARCH(shader_unref)(dev, lib->stages[i].shader);
   }
   vk_free2(&dev->vk.alloc, alloc, lib->state_mem);
   if (lib->base.layout)
      vk_pipeline_layout_unref(vk_dev, lib->base.layout);
   vk_pipeline_free(vk_dev, alloc, vk_pipeline);
}

static const struct vk_pipeline_ops graphics_pipeline_library_ops = {
   .destroy = graphics_pipeline_library_destroy,
};

static const struct vk_pipeline_ops compute_pipeline_ops = {
   .destroy = compute_pipeline_destroy,
   .get_executable_properties = pipeline_get_executable_properties,
   .get_executable_statistics = pipeline_get_executable_statistics,
   .get_internal_representations = pipeline_get_internal_representations,
   .cmd_bind = pipeline_cmd_bind,
};

/* ---------------------------------------------------------------------- */
/* Shader lookup and compile                                               */

/* Everything about a layout that the shader lowering reads. */
static void
hash_layout(struct mesa_blake3 *ctx, const struct vk_pipeline_layout *layout)
{
   static const blake3_hash zero;

   uint32_t set_count = layout ? layout->set_count : 0;
   _mesa_blake3_update(ctx, &set_count, sizeof(set_count));
   for (uint32_t i = 0; i < set_count; i++) {
      const struct vk_descriptor_set_layout *sl = layout->set_layouts[i];
      _mesa_blake3_update(ctx, sl ? sl->blake3 : zero, sizeof(blake3_hash));
   }
   /* Push constant ranges do not change the code (offsets are the API's),
    * so they are not part of the key. */
}

struct stage {
   const VkPipelineShaderStageCreateInfo *info;
   struct vk_pipeline_robustness_state rs;
   blake3_hash stage_hash;
   blake3_hash key;
   nir_shader *nir;
   const nir_shader *lib_nir;
   struct mali_shader *lib_shader;
   struct mali_shader *shader;
   bool cache_hit;
   int64_t duration_ns;
   bool has_fs_link;
   uint64_t fs_reads;
   uint32_t fs_noperspective;
   /* Vertex stage: the generic varying slots the fragment stage reads (~0: all, for a
    * pipeline whose fragment stage is unknown). */
   uint64_t keep_outputs;
   /* Vertex stage: the fragment stage's noperspective mask
    * (mali_shader_compile_info::noperspective). */
   uint32_t noperspective;
};

static struct vk_pipeline_cache *
pick_cache(struct mali_device *dev, VkPipelineCache handle)
{
   VK_FROM_HANDLE(vk_pipeline_cache, cache, handle);
   return cache ? cache : dev->vk.mem_cache;
}

static void
stage_init(struct mali_device *dev, VkPipelineCreateFlags2KHR flags,
           const void *pipeline_pNext, const VkPipelineShaderStageCreateInfo *info,
           struct stage *st)
{
   memset(st, 0, sizeof(*st));
   st->keep_outputs = ~0ull;
   st->info = info;
   vk_pipeline_robustness_state_fill(&dev->vk.robustness_state, &st->rs,
                                     pipeline_pNext, info->pNext);
#if PAN_ARCH == 7
   /* A v7 Vertex job shades every vertex of the draw's index range,
    * including ones no index names (mali_jm_cmd_draw_v7.c), which the
    * application never meant to run. A vertex shader that pulls its
    * vertices out of a storage buffer by gl_VertexIndex can compute an
    * address far outside the buffer for one of those: ARMSX2's line
    * expansion reads vertex BaseVertex + n - 1, which wraps to 2^32 - 1
    * when BaseVertex and n are 0, and the unchecked load there faults the
    * GPU context. Vertex shaders get bounds-checked storage buffer loads,
    * as with robustBufferAccess (the loads are clamped, not branched
    * around: mali_nir_lower_bounded_loads.c); the hash below keeps them
    * apart in the caches. */
   if (info->stage == VK_SHADER_STAGE_VERTEX_BIT &&
       st->rs.storage_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT)
      st->rs.storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT;
#endif
   vk_pipeline_hash_shader_stage(flags, info, &st->rs, st->stage_hash);
}

static bool
stage_lookup(struct mali_device *dev, struct vk_pipeline_cache *cache, struct stage *st)
{
   if (!cache)
      return false;

   struct vk_pipeline_cache_object *obj =
      vk_pipeline_cache_lookup_object(cache, st->key, sizeof(st->key),
                                      &MALI_PER_ARCH(shader_cache_ops), &st->cache_hit);
   if (!obj) {
      st->cache_hit = false;
      return false;
   }
   st->shader = container_of(obj, struct mali_shader, base);
   st->cache_hit = true;
   p_atomic_inc(&dev->pipeline_stats.shader_cache_hits);
   return true;
}

/* The stage's SPIR-V, from its module or an inline VkShaderModuleCreateInfo. */
static bool
stage_spirv(const VkPipelineShaderStageCreateInfo *info, const uint32_t **words,
            size_t *size)
{
   VK_FROM_HANDLE(vk_shader_module, module, info->module);
   if (module) {
      *words = (const uint32_t *)module->data;
      *size = module->size;
      return true;
   }
   const VkShaderModuleCreateInfo *minfo =
      vk_find_struct_const(info->pNext, SHADER_MODULE_CREATE_INFO);
   if (!minfo)
      return false;
   *words = minfo->pCode;
   *size = minfo->codeSize;
   return true;
}

/* SPIR-V -> NIR -> generic lowering. */
static VkResult
stage_to_nir(struct mali_device *dev, VkPipelineCreateFlags2KHR flags, struct stage *st)
{
   if (st->nir)
      return VK_SUCCESS;
   if (st->lib_nir) {
      st->nir = nir_shader_clone(NULL, st->lib_nir);
      return st->nir ? VK_SUCCESS : vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   const uint32_t *words;
   size_t size;
   if (!stage_spirv(st->info, &words, &size) || size % 4 != 0 ||
       !mali_spirv_structure_ok(words, size / 4))
      return vk_errorf(dev, VK_ERROR_INVALID_SHADER_NV,
                       "malformed SPIR-V for the %s stage",
                       mesa_shader_stage_name(vk_to_mesa_shader_stage(st->info->stage)));

   const mesa_shader_stage stage = vk_to_mesa_shader_stage(st->info->stage);
   const struct spirv_to_nir_options spirv_options = MALI_PER_ARCH(shader_spirv_options)(&st->rs);
   VkResult result =
      vk_pipeline_shader_stage_to_nir(&dev->vk, flags, st->info, &spirv_options,
                                      MALI_PER_ARCH(shader_nir_options)(dev, stage), NULL,
                                      &st->nir);
   if (result != VK_SUCCESS)
      return vk_errorf(dev, VK_ERROR_INVALID_SHADER_NV,
                       "the %s stage's SPIR-V was rejected by the SPIR-V front end",
                       mesa_shader_stage_name(stage));

   MALI_PER_ARCH(shader_preprocess)(dev, st->nir);
   return VK_SUCCESS;
}

/*
 * MALISX2_MEASURE=shaders: every stage compiled (not cache hits) is
 * written as <dir>/shaders/<key>.<stage>.spv and .bin, with a line in
 * index.txt, so the machine code of an application's shaders can be
 * disassembled offline.
 */
static void
stage_dump(const struct stage *st, const struct mali_shader *s)
{
   static simple_mtx_t lock = SIMPLE_MTX_INITIALIZER;
   const char *dir = mali_measure_shader_dir();
   if (!dir || !st->info)
      return;
   simple_mtx_lock(&lock);

   const char *sname = s->stage == MESA_SHADER_VERTEX     ? "vs"
                       : s->stage == MESA_SHADER_FRAGMENT ? "fs"
                                                          : "cs";
   uint64_t key;
   memcpy(&key, st->key, sizeof(key));
   char path[512];
   const uint32_t *words;
   size_t size;
   if (stage_spirv(st->info, &words, &size)) {
      snprintf(path, sizeof(path), "%s/%016" PRIx64 ".%s.spv", dir, key, sname);
      FILE *f = mali_measure_shader_fopen(path, "wb");
      if (f) {
         fwrite(words, 1, size, f);
         fclose(f);
      }
   }
   snprintf(path, sizeof(path), "%s/%016" PRIx64 ".%s.bin", dir, key, sname);
   FILE *f = mali_measure_shader_fopen(path, "wb");
   if (f) {
      fwrite(s->bin, 1, s->bin_size, f);
      fclose(f);
   }
#if PAN_ARCH == 7
   /* The compiler's static estimate: registers, spills, and cycles per
    * quad in the arithmetic, load/store, varying and texture units. */
   snprintf(path, sizeof(path), "%s/%016" PRIx64 ".%s.stats", dir, key, sname);
   f = mali_measure_shader_fopen(path, "w");
   if (f) {
      pan_bifrost_stats_verbose(f, &s->info.stats.bifrost, s->info.tls_size);
      fclose(f);
   }
#endif
   snprintf(path, sizeof(path), "%s/index.txt", dir);
   f = mali_measure_shader_fopen(path, "a");
   if (f) {
      fprintf(f, "%016" PRIx64 " %s bytes=%u regs=%u fau=%u entry=%s\n", key, sname,
              s->bin_size, s->info.work_reg_count, s->fau.total_count,
              st->info->pName);
      fclose(f);
   }
   simple_mtx_unlock(&lock);
}

/* The varying slots a fragment shader reads, from its input variables and any lowered loads. */
static uint64_t
fs_input_mask(nir_shader *nir)
{
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   uint64_t m = nir->info.inputs_read;
   nir_foreach_shader_in_variable(var, nir)
      m |= BITFIELD64_RANGE(var->data.location,
                            MAX2(glsl_count_vec4_slots(var->type, true, false), 1));
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
            if (i->intrinsic == nir_intrinsic_load_input ||
                i->intrinsic == nir_intrinsic_load_interpolated_input ||
                i->intrinsic == nir_intrinsic_load_per_vertex_input) {
               const nir_io_semantics sem = nir_intrinsic_io_semantics(i);
               m |= BITFIELD64_RANGE(sem.location, MAX2(sem.num_slots, 1));
            }
         }
      }
   }
   return m;
}

/* What the vertex stage's compile needs from the fragment stage. */
struct fs_link {
   uint64_t reads;          /* fs_input_mask */
   uint64_t noperspective;  /* pan_nir_collect_noperspective_varyings_fs */
};

/* The fragment stage's fs_link, which the vertex stage's key needs before
 * any cache lookup: kept in the pipeline cache as raw data under the fragment
 * stage's hash (SPIR-V, specialization, robustness), so a pipeline whose two
 * shaders are cached needs no NIR at all. Without it, every pipeline creation
 * took the fragment stage through spirv_to_nir and the Bifrost preprocessing
 * even on a full cache hit (Vita3K re-creates its pipelines each session). */
static VkResult
fs_link_info(struct mali_device *dev, struct vk_pipeline_cache *cache,
             VkPipelineCreateFlags2KHR flags, struct stage *fs, struct fs_link *link)
{
   if (fs->has_fs_link) {
      link->reads = fs->fs_reads;
      link->noperspective = fs->fs_noperspective;
      return VK_SUCCESS;
   }

   uint8_t key[2 + sizeof(fs->stage_hash)];
   memcpy(key, "fl", 2);
   memcpy(key + 2, fs->stage_hash, sizeof(fs->stage_hash));

   if (cache) {
      bool hit;
      struct vk_pipeline_cache_object *obj = vk_pipeline_cache_lookup_object(
         cache, key, sizeof(key), &vk_raw_data_cache_object_ops, &hit);
      if (obj) {
         const struct vk_raw_data_cache_object *raw =
            container_of(obj, struct vk_raw_data_cache_object, base);
         const bool ok = raw->data_size == sizeof(*link);
         if (ok)
            memcpy(link, raw->data, sizeof(*link));
         vk_pipeline_cache_object_unref(&dev->vk, obj);
         if (ok)
            return VK_SUCCESS;
      }
   }

   VkResult result = stage_to_nir(dev, flags, fs);
   if (result != VK_SUCCESS)
      return result;
   link->reads = fs_input_mask(fs->nir);
   link->noperspective = pan_nir_collect_noperspective_varyings_fs(fs->nir);

   if (cache) {
      struct vk_raw_data_cache_object *raw =
         vk_raw_data_cache_object_create(&dev->vk, key, sizeof(key), link, sizeof(*link));
      if (raw)
         vk_pipeline_cache_object_unref(&dev->vk, vk_pipeline_cache_add_object(cache, &raw->base));
   }
   return VK_SUCCESS;
}

/*
 * The cross-stage dead-varying elimination panvk lacks: the generic vertex outputs
 * (VARYING_SLOT_VAR0..31) that the fragment shader does not read become temporaries and
 * their stores go, so the vertex shader writes, and the varying buffer holds, only what the
 * fragment shader reads. Arm's driver does the same: hakuX's vertex shader writes nine
 * outputs (144 bytes a vertex) and its fragment shaders read one or two; with all nine in
 * the buffer a 224k-vertex pass took 0.25 ms longer a frame
 * (docs/bringup/hakux-g615-gpu-2026-10-29.md).
 */
static void
strip_unused_outputs(nir_shader *nir, uint64_t keep)
{
   bool progress = false;
   nir_foreach_shader_out_variable_safe(var, nir) {
      const int loc = var->data.location;
      if (loc < VARYING_SLOT_VAR0 || loc > VARYING_SLOT_VAR31)
         continue;
      const unsigned slots = glsl_count_vec4_slots(var->type, false, false);
      if (BITFIELD64_RANGE(loc, MAX2(slots, 1)) & keep)
         continue;
      var->data.mode = nir_var_shader_temp;
      exec_node_remove(&var->node);
      exec_list_push_tail(&nir->variables, &var->node);
      progress = true;
   }
   if (!progress)
      return;
   nir_fixup_deref_modes(nir);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

static VkResult
stage_compile(struct mali_device *dev, struct vk_pipeline_cache *cache,
              VkPipelineCreateFlags2KHR flags, struct stage *st,
              const struct vk_pipeline_layout *layout,
              const struct vk_graphics_pipeline_state *state,
              const struct mali_shader *vs)
{
   int64_t start = os_time_get_nano();

   VkResult result = stage_to_nir(dev, flags, st);
   if (result != VK_SUCCESS)
      return result;
   if (st->keep_outputs != ~0ull && st->nir->info.stage == MESA_SHADER_VERTEX)
      strip_unused_outputs(st->nir, st->keep_outputs);

   const struct mali_shader_compile_info info = {
      .nir = st->nir,
      .rs = &st->rs,
      .layout = layout,
      .state = state,
      .vs_varying_layout = vs ? &vs->info.varyings.formats : NULL,
      .vs_clip_distances = vs ? vs->vs.clip_distances : 0,
      .noperspective = st->noperspective,
   };
   st->nir = NULL; /* consumed */

   struct mali_shader *shader;
   result = MALI_PER_ARCH(shader_compile)(dev, &info, st->key, &shader);
   if (result != VK_SUCCESS)
      return result;
   p_atomic_inc(&dev->pipeline_stats.shaders_compiled);
   stage_dump(st, shader);

   if (cache) {
      struct vk_pipeline_cache_object *obj =
         vk_pipeline_cache_add_object(cache, &shader->base);
      shader = container_of(obj, struct mali_shader, base);
   }
   st->shader = shader;
   st->duration_ns = os_time_get_nano() - start;
   return VK_SUCCESS;
}

static void
stage_finish(struct mali_device *dev, struct stage *st)
{
   ralloc_free(st->nir);
   st->nir = NULL;
   MALI_PER_ARCH(shader_unref)(dev, st->lib_shader);
   st->lib_shader = NULL;
   MALI_PER_ARCH(shader_unref)(dev, st->shader);
   st->shader = NULL;
}

#if MALI_WITH_POLY && PAN_ARCH >= 10
/*
 * The shaders of a geometry or tessellation pipeline in the pipeline cache:
 * each as a shader object under the key the compile gave it (the set's key
 * and its index, mali_shader.c gs_variant), and the set's other fields as a
 * raw object under the set's key and POLY_SET_META_INDEX.
 */
#define POLY_SET_META_INDEX 100

static void
poly_sub_key(const blake3_hash key, unsigned index, blake3_hash out)
{
   struct mesa_blake3 h;
   _mesa_blake3_init(&h);
   _mesa_blake3_update(&h, key, sizeof(blake3_hash));
   _mesa_blake3_update(&h, &index, sizeof(index));
   _mesa_blake3_final(&h, out);
}

/* set: the struct, of set_size bytes, whose shader pointers are slots[i]
 * (index[i] the compile's index of each). */
static bool
poly_set_lookup(struct mali_device *dev, struct vk_pipeline_cache *cache, const blake3_hash key,
                void *set, size_t set_size, struct mali_shader **const *slots,
                const unsigned *index, unsigned n)
{
   if (!cache)
      return false;
   blake3_hash k;
   poly_sub_key(key, POLY_SET_META_INDEX, k);
   struct vk_pipeline_cache_object *obj =
      vk_pipeline_cache_lookup_object(cache, k, sizeof(k), &vk_raw_data_cache_object_ops, NULL);
   if (!obj)
      return false;
   const struct vk_raw_data_cache_object *raw =
      container_of(obj, struct vk_raw_data_cache_object, base);
   uint32_t present = 0;
   const bool ok = raw->data_size == sizeof(present) + set_size;
   if (ok) {
      memcpy(&present, raw->data, sizeof(present));
      memcpy(set, (const uint8_t *)raw->data + sizeof(present), set_size);
   }
   vk_pipeline_cache_object_unref(&dev->vk, obj);
   if (!ok)
      return false;

   for (unsigned i = 0; i < n; i++)
      *slots[i] = NULL;
   for (unsigned i = 0; i < n; i++) {
      if (!(present & BITFIELD_BIT(i)))
         continue;
      poly_sub_key(key, index[i], k);
      obj = vk_pipeline_cache_lookup_object(cache, k, sizeof(k), &MALI_PER_ARCH(shader_cache_ops),
                                            NULL);
      if (!obj) {
         for (unsigned j = 0; j < i; j++)
            MALI_PER_ARCH(shader_unref)(dev, *slots[j]);
         for (unsigned j = 0; j < n; j++)
            *slots[j] = NULL;
         return false;
      }
      *slots[i] = container_of(obj, struct mali_shader, base);
   }
   p_atomic_inc(&dev->pipeline_stats.shader_cache_hits);
   return true;
}

static void
poly_set_add(struct mali_device *dev, struct vk_pipeline_cache *cache, const blake3_hash key,
             void *set, size_t set_size, struct mali_shader **const *slots, unsigned n)
{
   if (!cache)
      return;
   uint32_t present = 0;
   struct mali_shader *saved[8];
   assert(n <= ARRAY_SIZE(saved));
   for (unsigned i = 0; i < n; i++) {
      saved[i] = *slots[i];
      if (!*slots[i])
         continue;
      present |= BITFIELD_BIT(i);
      struct vk_pipeline_cache_object *obj = vk_pipeline_cache_add_object(cache, &(*slots[i])->base);
      saved[i] = *slots[i] = container_of(obj, struct mali_shader, base);
      *slots[i] = NULL;
   }
   /* The fields without the shader pointers. */
   uint8_t data[sizeof(present) + 256];
   assert(set_size <= sizeof(data) - sizeof(present));
   memcpy(data, &present, sizeof(present));
   memcpy(data + sizeof(present), set, set_size);
   for (unsigned i = 0; i < n; i++)
      *slots[i] = saved[i];

   blake3_hash k;
   poly_sub_key(key, POLY_SET_META_INDEX, k);
   struct vk_raw_data_cache_object *raw =
      vk_raw_data_cache_object_create(&dev->vk, k, sizeof(k), data, sizeof(present) + set_size);
   if (raw) {
      struct vk_pipeline_cache_object *obj = vk_pipeline_cache_add_object(cache, &raw->base);
      vk_pipeline_cache_object_unref(&dev->vk, obj);
   }
}
#endif

/* VkPipelineCreationFeedbackCreateInfo, if the application chained one. */
static void
write_feedback(const void *pNext, const struct stage *stages, uint32_t stage_count,
               bool app_cache, int64_t duration_ns)
{
   const VkPipelineCreationFeedbackCreateInfo *fb =
      vk_find_struct_const(pNext, PIPELINE_CREATION_FEEDBACK_CREATE_INFO);
   if (!fb)
      return;

   bool all_hit = stage_count > 0;
   for (uint32_t i = 0; i < stage_count; i++)
      all_hit &= stages[i].cache_hit;

   if (fb->pPipelineCreationFeedback) {
      fb->pPipelineCreationFeedback->flags =
         VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT |
         (all_hit && app_cache ?
             VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT : 0);
      fb->pPipelineCreationFeedback->duration = duration_ns;
   }

   for (uint32_t i = 0; i < fb->pipelineStageCreationFeedbackCount && i < stage_count; i++) {
      fb->pPipelineStageCreationFeedbacks[i].flags =
         VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT |
         (stages[i].cache_hit && app_cache ?
             VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT : 0);
      fb->pPipelineStageCreationFeedbacks[i].duration = stages[i].duration_ns;
   }
}

/* ---------------------------------------------------------------------- */
/* Graphics                                                                */

/*
 * Dynamic states that feed none of the baked words: the draw encoder
 * handles them itself (viewport and scissor registers, blend constants in
 * the blend descriptor and FAU, line width, vertex buffers).
 */
static bool
baked_words_use_dynamic_state(const BITSET_WORD *dynamic)
{
   BITSET_DECLARE(d, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX);
   BITSET_COPY(d, dynamic);

   static const enum mesa_vk_dynamic_graphics_state independent[] = {
      MESA_VK_DYNAMIC_VI,
      MESA_VK_DYNAMIC_VI_BINDINGS_VALID,
      MESA_VK_DYNAMIC_VI_BINDING_STRIDES,
      MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT,
      MESA_VK_DYNAMIC_VP_VIEWPORTS,
      MESA_VK_DYNAMIC_VP_SCISSOR_COUNT,
      MESA_VK_DYNAMIC_VP_SCISSORS,
      MESA_VK_DYNAMIC_RS_LINE_WIDTH,
      MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS,
      /* The runtime marks advanced blending dynamic when the feature is
       * off (always, here); nothing reads it. */
      MESA_VK_DYNAMIC_CB_BLEND_ADVANCED,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(independent); i++)
      BITSET_CLEAR(d, independent[i]);

   return !BITSET_IS_EMPTY(d);
}

/* The graphics state the fragment lowering reads. */
static void
hash_fs_state(struct mesa_blake3 *ctx, const struct mali_device *dev,
              const struct vk_graphics_pipeline_state *state)
{
   bool sample_shading = state->ms && state->ms->sample_shading_enable;
   uint32_t view_mask = state->mv ? state->mv->view_mask : 0;
   /* Whether the fragment shader keeps its ATEST (mali_shader.c). */
   bool a2c = BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) ||
              (state->ms && state->ms->alpha_to_coverage_enable);
   uint32_t roa = state->rasterization_order_access;
   /* Whether it keeps its second colour output. */
   bool dual_src = MALI_PER_ARCH(shader_fs_keeps_dual_source)(dev, state);
   _mesa_blake3_update(ctx, &sample_shading, sizeof(sample_shading));
   _mesa_blake3_update(ctx, &view_mask, sizeof(view_mask));
   _mesa_blake3_update(ctx, &a2c, sizeof(a2c));
   _mesa_blake3_update(ctx, &roa, sizeof(roa));
   _mesa_blake3_update(ctx, &dual_src, sizeof(dual_src));
   if (state->ial)
      _mesa_blake3_update(ctx, state->ial, sizeof(*state->ial));
   if (state->cal)
      _mesa_blake3_update(ctx, state->cal, sizeof(*state->cal));
#if PAN_ARCH < 9
   /* Which output locations feed an attachment (mali_shader.c
    * location_attachment). */
   if (state->rp)
      _mesa_blake3_update(ctx, &state->rp->color_attachment_count,
                          sizeof(state->rp->color_attachment_count));
#endif
}

/* Descriptor sets a stage's resource table reads: the sets it indexes and
 * the sets its dynamic buffer copies come from. */
static uint16_t
stage_sets(const struct mali_shader *s)
{
   uint32_t m = s->desc.used_set_mask;
   for (uint32_t i = 0; i < s->desc.dyn_bufs.count; i++)
      m |= BITFIELD_BIT(MALI_COPY_DESC_HANDLE_SET(s->desc.dyn_bufs.map[i]));
   return (uint16_t)m;
}

/* Everything mali_gfx_vs_srt (mali_cmd_state.h) reads from the pipeline side,
 * with unused entries zero. */
struct vs_srt_key {
   struct mali_shader_desc_info desc;
   uint32_t dynamic_vi, dynamic_strides;
   uint32_t attributes_valid, bindings_valid;
   struct {
      uint32_t binding, format, offset;
   } attr[MESA_VK_MAX_VERTEX_ATTRIBUTES];
   struct {
      uint32_t input_rate, divisor, stride;
   } binding[MESA_VK_MAX_VERTEX_BINDINGS];
};

/* Everything mali_gfx_fs_srt reads from the pipeline side. */
struct fs_srt_key {
   uint32_t has_fs;
   struct mali_shader_desc_info desc;
   struct pan_varying_layout vs_formats, fs_formats;
};

static void
copy_varying_layout(struct pan_varying_layout *dst, const struct pan_varying_layout *src)
{
   dst->count = src->count;
   dst->known = src->known;
   dst->generic_size_B = src->generic_size_B;
   for (unsigned i = 0; i < src->count && i < ARRAY_SIZE(dst->slots); i++)
      dst->slots[i] = src->slots[i];
}

/* The bind block (struct mali_gfx_bind): register words, the static
 * states the draw reads, table keys, and on v9 and v11 a GPU copy of the
 * Depth/stencil descriptor when nothing dynamic feeds it. */
static VkResult
fill_bind(struct mali_device *dev, struct mali_graphics_pipeline *p)
{
   struct mali_gfx_bind *bd = &p->bind;
   const struct mali_gfx_baked *bk = &p->baked;
   const BITSET_WORD *set = p->state.set;

   bd->spd[0] = bk->vs_pos_spd;
   bd->spd[1] = bk->vs_var_spd;
   bd->spd[2] = bk->fs_spd;
   bd->tiler_flags = bk->tiler_flags;
   bd->dcd0 = bk->dcd0[0];
   bd->dcd0_oq = bk->dcd0[1];
   bd->dcd1 = bk->dcd1;
   bd->dcd2 = bk->dcd2;
   bd->vary_size = p->fs ? p->vs->info.varyings.formats.generic_size_B : 0;
   bd->tls_size = bk->tls_size;
   bd->dynamic = bk->uses_dynamic_state;
   /* The last pre-rasterization stage may write no gl_Position: the
    * position is then undefined, and there is no position for the tiler
    * to read (v7 reads address 0, v9 ends the job with a data fault, v11
    * with a stream error). The pipeline draws nothing, whatever its
    * rasterizer discard state. */
   bd->discard = !(p->vs->info.outputs_written & VARYING_BIT_POS) ||
                 (!bk->uses_dynamic_state && p->state.rs.rasterizer_discard_enable);
   /* A dynamic topology keeps the point size (mali_cmd_draw.c reads
    * baked.prim only when it is static). */
   bd->lines = bk->prim != MESA_PRIM_COUNT && u_reduced_prim(bk->prim) == MESA_PRIM_LINES;
   bd->has_fs = p->fs != NULL;
#if PAN_ARCH >= 9
   /* What the pass's provoking-vertex bit changes: which vertex a flat
    * input comes from (the compiler notes any flat varying load), and
    * which vertex's layer the tiler takes. The rasterization of the other
    * draws is the same in either mode. */
   if ((p->fs && p->fs->info.bifrost.uses_flat_shading) ||
       (p->vs->info.outputs_written & VARYING_BIT_LAYER))
      bd->pv_need = p->state.rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
                       ? MALI_PV_LAST
                       : MALI_PV_FIRST;
#endif
   /* The geometry and tessellation lowerings order their primitives'
    * vertices by the provoking-vertex mode, a system value taken from the
    * command buffer's state (mali_gfx_fill_sysvals), which a pipeline
    * without dynamic state does not copy at bind: MALI_GFX_SLOW_POLY has
    * the draw copy it. */
   bd->slow = MALI_GFX_SLOW_ANY | (bd->dynamic ? MALI_GFX_SLOW_DYNAMIC : 0) |
              (p->gs || p->tess ? MALI_GFX_SLOW_POLY : 0) |
              (bd->pv_need == MALI_PV_FIRST  ? MALI_GFX_SLOW_FLAT_FIRST
               : bd->pv_need == MALI_PV_LAST ? MALI_GFX_SLOW_FLAT_LAST
                                             : 0);
   bd->vs_sets = stage_sets(p->vs);
   bd->vs_first_vertex =
      BITSET_TEST(p->vs->fau.used_sysvals,
                  offsetof(struct mali_graphics_sysvals, vs.first_vertex) / MALI_FAU_WORD_SIZE);
   bd->vs_base_instance =
      BITSET_TEST(p->vs->fau.used_sysvals,
                  offsetof(struct mali_graphics_sysvals, vs.base_instance) / MALI_FAU_WORD_SIZE);
   bd->vs_draw_id =
      BITSET_TEST(p->vs->fau.used_sysvals,
                  offsetof(struct mali_graphics_sysvals, draw_id) / MALI_FAU_WORD_SIZE);
   bd->fs_sets = p->fs ? stage_sets(p->fs) : 0;

   bd->static_mask = 0;
   if (BITSET_TEST(set, MESA_VK_DYNAMIC_VI))
      bd->static_mask |= MALI_GFX_STATIC_VI;
   if (BITSET_TEST(set, MESA_VK_DYNAMIC_VI_BINDING_STRIDES))
      bd->static_mask |= MALI_GFX_STATIC_STRIDES;
   if (BITSET_TEST(set, MESA_VK_DYNAMIC_VP_VIEWPORTS))
      bd->static_mask |= MALI_GFX_STATIC_VIEWPORTS;
   if (BITSET_TEST(set, MESA_VK_DYNAMIC_VP_SCISSORS))
      bd->static_mask |= MALI_GFX_STATIC_SCISSORS;
   if (BITSET_TEST(set, MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS))
      bd->static_mask |= MALI_GFX_STATIC_BLEND_CONSTANTS;
   if (BITSET_TEST(set, MESA_VK_DYNAMIC_RS_LINE_WIDTH))
      bd->static_mask |= MALI_GFX_STATIC_LINE_WIDTH;
   if (BITSET_TEST(set, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP))
      bd->static_mask |= MALI_GFX_STATIC_IAL;

   bd->line_width = p->state.rs.line.width;
   bd->ial = p->state.ial;

   struct vs_srt_key vkey;
   memset(&vkey, 0, sizeof(vkey));
   vkey.desc = p->vs->desc;
   vkey.dynamic_vi = !(bd->static_mask & MALI_GFX_STATIC_VI);
   vkey.dynamic_strides = !(bd->static_mask & MALI_GFX_STATIC_STRIDES);
   if (!vkey.dynamic_vi) {
      vkey.attributes_valid = p->vi.attributes_valid;
      vkey.bindings_valid = p->vi.bindings_valid;
      u_foreach_bit(a, p->vi.attributes_valid) {
         vkey.attr[a].binding = p->vi.attributes[a].binding;
         vkey.attr[a].format = p->vi.attributes[a].format;
         vkey.attr[a].offset = p->vi.attributes[a].offset;
      }
      u_foreach_bit(b, p->vi.bindings_valid) {
         vkey.binding[b].input_rate = p->vi.bindings[b].input_rate;
         vkey.binding[b].divisor = p->vi.bindings[b].divisor;
      }
   }
   if (!vkey.dynamic_strides) {
      for (unsigned b = 0; b < MESA_VK_MAX_VERTEX_BINDINGS; b++)
         vkey.binding[b].stride = p->state.vi_binding_strides[b];
   }
   bd->vs_srt_key = mali_device_intern_key(dev, &vkey, sizeof(vkey));

   struct fs_srt_key fkey;
   memset(&fkey, 0, sizeof(fkey));
   if (p->fs) {
      fkey.has_fs = 1;
      fkey.desc = p->fs->desc;
      if (p->fs->desc.needs_varying_descs) {
         copy_varying_layout(&fkey.vs_formats, &p->vs->info.varyings.formats);
         copy_varying_layout(&fkey.fs_formats, &p->fs->info.varyings.formats);
      }
   }
   bd->fs_srt_key = mali_device_intern_key(dev, &fkey, sizeof(fkey));

   bd->zsd = 0;
#if PAN_ARCH >= 9
   if (!bk->uses_dynamic_state) {
      if (mali_bo_pool_alloc(&dev->desc_pool, sizeof(bk->zsd), 32, &p->zsd_mem) !=
          MALI_KBASE_SUCCESS)
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      memcpy(p->zsd_mem.cpu, bk->zsd, sizeof(bk->zsd));
      bd->zsd = p->zsd_mem.gpu_va;
   }
#else
   /* v7 has no Depth/stencil descriptor: the draw copies baked.zsd into
    * its fragment Renderer State Descriptor (mali_jm_cmd_draw_v7.c
    * build_fs_rsd). */
#endif
   return VK_SUCCESS;
}

#if PAN_ARCH == 7
#define CLIP_FS_TAG "mali-v7-clip-fs"
#define CLIP_FS_NAME "mali_v7_clip_fs"
#elif PAN_ARCH == 9
#define CLIP_FS_TAG "mali-v9-clip-fs"
#define CLIP_FS_NAME "mali_v9_clip_fs"
#else
#define CLIP_FS_TAG "mali-v11-clip-fs"
#define CLIP_FS_NAME "mali_v11_clip_fs"
#endif

/*
 * Clipping is done in the fragment shader (mali_shader.c, "Clip
 * distances"), so a pipeline whose vertex shader writes clip distances and
 * that has no fragment shader gets one that only clips: an empty fragment
 * shader, to which the fragment compile adds the clip discard. Like no
 * fragment shader, it writes no colour (every colour target stays off,
 * mali_pipeline_state.c pack_blend); its discard makes the depth/stencil
 * update late, so a clipped fragment writes no depth or stencil. The draw
 * takes it as the pipeline's fragment shader on every arch: on v9 and
 * later its Draw descriptor flags and the vertex packet's varying part
 * follow from it (pack_flags, fill_bind) as for one the application gave.
 */
static bool
vs_writes_clip_distances(const struct mali_shader *vs)
{
   const struct pan_varying_layout *vl = &vs->info.varyings.formats;
   return pan_varying_layout_find_slot(vl, VARYING_SLOT_CLIP_DIST0) ||
          pan_varying_layout_find_slot(vl, VARYING_SLOT_CLIP_DIST1);
}

/* Its cache key covers what its compile reads: the vertex shader's
 * varying layout and the fragment state (hash_fs_state). */
static void
clip_fs_key(const struct mali_device *dev, const struct vk_graphics_pipeline_state *state,
            const struct mali_shader *vs, blake3_hash key)
{
   struct pan_varying_layout vl;
   memset(&vl, 0, sizeof(vl));
   copy_varying_layout(&vl, &vs->info.varyings.formats);

   struct mesa_blake3 h;
   _mesa_blake3_init(&h);
   _mesa_blake3_update(&h, CLIP_FS_TAG, sizeof(CLIP_FS_TAG) - 1);
   _mesa_blake3_update(&h, &vl, sizeof(vl));
   _mesa_blake3_update(&h, &vs->vs.clip_distances, sizeof(vs->vs.clip_distances));
   hash_fs_state(&h, dev, state);
   _mesa_blake3_final(&h, key);
}

static VkResult
clip_fs_compile(struct mali_device *dev, struct vk_pipeline_cache *cache,
                const struct vk_graphics_pipeline_state *state, const struct mali_shader *vs,
                struct stage *st)
{
   const int64_t start = os_time_get_nano();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, MALI_PER_ARCH(shader_nir_options)(dev, MESA_SHADER_FRAGMENT),
      CLIP_FS_NAME);
   MALI_PER_ARCH(shader_preprocess)(dev, b.shader);

   /* The shader reads no buffer or image. */
   const struct vk_pipeline_robustness_state rs = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
   };
   const struct mali_shader_compile_info info = {
      .nir = b.shader,
      .rs = &rs,
      .state = state,
      .vs_varying_layout = &vs->info.varyings.formats,
      .vs_clip_distances = vs->vs.clip_distances,
   };

   struct mali_shader *shader;
   VkResult result = MALI_PER_ARCH(shader_compile)(dev, &info, st->key, &shader);
   if (result != VK_SUCCESS)
      return result;
   p_atomic_inc(&dev->pipeline_stats.shaders_compiled);

   if (cache) {
      struct vk_pipeline_cache_object *obj =
         vk_pipeline_cache_add_object(cache, &shader->base);
      shader = container_of(obj, struct mali_shader, base);
   }
   st->shader = shader;
   st->duration_ns = os_time_get_nano() - start;
   return VK_SUCCESS;
}

#if MALI_WITH_POLY && PAN_ARCH >= 10
/* The tessellator's output primitives (mali_shader.h struct
 * mali_tess_shaders). */
static enum mesa_prim
tess_prim(const struct mali_tess_shaders *t)
{
   if (t->points)
      return MESA_PRIM_POINTS;
   return t->mode == TESS_PRIMITIVE_ISOLINES ? MESA_PRIM_LINES : MESA_PRIM_TRIANGLES;
}
#endif

static uint32_t
lib_stage_mask(VkShaderStageFlagBits stage)
{
   return stage;
}

static VkResult
lib_add_stage(struct mali_device *dev, struct mali_graphics_pipeline_library *lib,
              const struct mali_lib_stage *src)
{
   for (uint32_t i = 0; i < lib->stage_count; i++) {
      if (lib->stages[i].stage == src->stage)
         return VK_SUCCESS;
   }
   assert(lib->stage_count < ARRAY_SIZE(lib->stages));
   struct mali_lib_stage *dst = &lib->stages[lib->stage_count++];
   memset(dst, 0, sizeof(*dst));
   dst->stage = src->stage;
   dst->rs = src->rs;
   memcpy(dst->stage_hash, src->stage_hash, sizeof(dst->stage_hash));
   if (src->nir) {
      dst->nir = nir_shader_clone(NULL, src->nir);
      if (!dst->nir)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   if (src->shader)
      dst->shader = mali_shader_ref(src->shader);
   dst->has_fs_link = src->has_fs_link;
   dst->fs_reads = src->fs_reads;
   dst->fs_noperspective = src->fs_noperspective;
   return VK_SUCCESS;
}

static void
vs_compute_key(const struct stage *vs, const struct vk_pipeline_layout *layout,
               uint32_t view_mask, uint64_t keep_outputs, uint32_t noperspective,
               blake3_hash out_key)
{
   struct mesa_blake3 h;
   _mesa_blake3_init(&h);
   _mesa_blake3_update(&h, "vs", 2);
   _mesa_blake3_update(&h, vs->stage_hash, sizeof(vs->stage_hash));
   hash_layout(&h, layout);
   _mesa_blake3_update(&h, &view_mask, sizeof(view_mask));
   _mesa_blake3_update(&h, &keep_outputs, sizeof(keep_outputs));
   _mesa_blake3_update(&h, &noperspective, sizeof(noperspective));
   _mesa_blake3_final(&h, out_key);
}

static VkResult
create_graphics_pipeline_library(struct mali_device *dev, VkPipelineCache cache_handle,
                                 const VkGraphicsPipelineCreateInfo *ci,
                                 const VkAllocationCallbacks *alloc, VkPipeline *out)
{
   const int64_t start = os_time_get_nano();
   const VkPipelineCreateFlags2KHR flags = vk_graphics_pipeline_create_flags(ci);
   VK_FROM_HANDLE(vk_pipeline_layout, layout, ci->layout);
   struct vk_pipeline_cache *cache = pick_cache(dev, cache_handle);
   const VkGraphicsPipelineLibraryCreateInfoEXT *libinfo =
      vk_find_struct_const(ci->pNext, GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT);
   const VkPipelineLibraryCreateInfoKHR *sub_libs =
      vk_find_struct_const(ci->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
   struct stage stages[5];
   uint32_t stage_count = 0;
   VkResult result = VK_SUCCESS;

   *out = VK_NULL_HANDLE;

   struct mali_graphics_pipeline_library *lib =
      vk_pipeline_zalloc(&dev->vk, &graphics_pipeline_library_ops,
                         VK_PIPELINE_BIND_POINT_GRAPHICS, flags, alloc, sizeof(*lib));
   if (!lib)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   lib->lib_flags = libinfo ? libinfo->flags : 0;
   if (layout)
      lib->base.layout = vk_pipeline_layout_ref(layout);

   if (sub_libs) {
      for (uint32_t i = 0; i < sub_libs->libraryCount; i++) {
         VK_FROM_HANDLE(vk_pipeline, vp, sub_libs->pLibraries[i]);
         struct mali_graphics_pipeline_library *sub = mali_graphics_pipeline_library(vp);
         lib->lib_flags |= sub->lib_flags;
         vk_graphics_pipeline_state_merge(&lib->state, &sub->state);
         if (!lib->base.layout && sub->base.layout)
            lib->base.layout = vk_pipeline_layout_ref(sub->base.layout);
         for (uint32_t j = 0; j < sub->stage_count; j++) {
            result = lib_add_stage(dev, lib, &sub->stages[j]);
            if (result != VK_SUCCESS)
               goto fail;
         }
      }
   }

   result = vk_graphics_pipeline_state_fill(&dev->vk, &lib->state, ci, NULL, NULL, 0, NULL,
                                            alloc, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT,
                                            &lib->state_mem);
   if (result != VK_SUCCESS)
      goto fail;

   bool has_poly_pre = false;
   for (uint32_t i = 0; i < ci->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *si = &ci->pStages[i];
      if (vk_pipeline_shader_stage_is_null(si))
         continue;
      if (si->stage == VK_SHADER_STAGE_GEOMETRY_BIT ||
          si->stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT ||
          si->stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)
         has_poly_pre = true;
   }
   for (uint32_t i = 0; i < lib->stage_count; i++) {
      if (lib->stages[i].stage == VK_SHADER_STAGE_GEOMETRY_BIT ||
          lib->stages[i].stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT ||
          lib->stages[i].stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)
         has_poly_pre = true;
   }

   uint32_t seen_stages = 0;
   for (uint32_t i = 0; i < lib->stage_count; i++)
      seen_stages |= lib_stage_mask(lib->stages[i].stage);

   for (uint32_t i = 0; i < ci->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *si = &ci->pStages[i];
      if (vk_pipeline_shader_stage_is_null(si))
         continue;
      switch (si->stage) {
      case VK_SHADER_STAGE_VERTEX_BIT:
      case VK_SHADER_STAGE_FRAGMENT_BIT:
#if MALI_WITH_POLY && PAN_ARCH >= 10
      case VK_SHADER_STAGE_GEOMETRY_BIT:
      case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
      case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
#endif
         break;
      default:
         result = vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                            "shader stage 0x%x is not supported", si->stage);
         goto fail;
      }

      if (seen_stages & lib_stage_mask(si->stage))
         continue;
      seen_stages |= lib_stage_mask(si->stage);

      struct stage *st = &stages[stage_count++];
      stage_init(dev, flags, ci->pNext, si, st);

      struct mali_lib_stage lst;
      memset(&lst, 0, sizeof(lst));
      lst.stage = si->stage;
      lst.rs = st->rs;
      memcpy(lst.stage_hash, st->stage_hash, sizeof(lst.stage_hash));

      if (si->stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
         if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR) {
            uint8_t fl_key[2 + sizeof(st->stage_hash)];
            memcpy(fl_key, "fl", 2);
            memcpy(fl_key + 2, st->stage_hash, sizeof(st->stage_hash));
            struct vk_pipeline_cache_object *obj =
               cache ? vk_pipeline_cache_lookup_object(cache, fl_key, sizeof(fl_key),
                                                       &vk_raw_data_cache_object_ops, NULL)
                     : NULL;
            if (!obj) {
               result = VK_PIPELINE_COMPILE_REQUIRED;
               goto fail;
            }
            vk_pipeline_cache_object_unref(&dev->vk, obj);
         }
         struct fs_link link;
         result = fs_link_info(dev, cache, flags, st, &link);
         if (result != VK_SUCCESS)
            goto fail;
         result = stage_to_nir(dev, flags, st);
         if (result != VK_SUCCESS)
            goto fail;
         lst.nir = st->nir;
         st->nir = NULL;
         lst.has_fs_link = true;
         lst.fs_reads = link.reads;
         lst.fs_noperspective = link.noperspective;
         st->cache_hit = true;
      } else if (si->stage == VK_SHADER_STAGE_VERTEX_BIT && !has_poly_pre) {
         const uint32_t view_mask = lib->state.mv ? lib->state.mv->view_mask : 0;
         vs_compute_key(st, lib->base.layout, view_mask, ~0ull, 0, st->key);
         stage_lookup(dev, cache, st);
         if (!st->shader) {
            if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR) {
               result = VK_PIPELINE_COMPILE_REQUIRED;
               goto fail;
            }
            result = stage_to_nir(dev, flags, st);
            if (result != VK_SUCCESS)
               goto fail;
            nir_shader *nir_keep = nir_shader_clone(NULL, st->nir);
            if (!nir_keep) {
               result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
               goto fail;
            }
            result = stage_compile(dev, cache, flags, st, lib->base.layout, &lib->state, NULL);
            if (result != VK_SUCCESS) {
               ralloc_free(nir_keep);
               goto fail;
            }
            lst.nir = nir_keep;
         } else {
            result = stage_to_nir(dev, flags, st);
            if (result != VK_SUCCESS)
               goto fail;
            lst.nir = st->nir;
            st->nir = NULL;
         }
         lst.shader = st->shader;
         st->shader = NULL;
      } else {
         result = stage_to_nir(dev, flags, st);
         if (result != VK_SUCCESS)
            goto fail;
         lst.nir = st->nir;
         st->nir = NULL;
      }

      lib->stages[lib->stage_count++] = lst;
   }

   lib->base.vk.stages = lib->state.shader_stages;
   write_feedback(ci->pNext, stages, stage_count, cache_handle != VK_NULL_HANDLE,
                  os_time_get_nano() - start);
   for (uint32_t i = 0; i < stage_count; i++)
      stage_finish(dev, &stages[i]);
   *out = vk_pipeline_to_handle(&lib->base.vk);
   return VK_SUCCESS;

fail:
   for (uint32_t i = 0; i < stage_count; i++)
      stage_finish(dev, &stages[i]);
   graphics_pipeline_library_destroy(&dev->vk, &lib->base.vk, alloc);
   return result;
}

static VkResult
create_graphics_pipeline(struct mali_device *dev, VkPipelineCache cache_handle,
                         const VkGraphicsPipelineCreateInfo *ci,
                         const VkAllocationCallbacks *alloc, VkPipeline *out)
{
   const VkPipelineCreateFlags2KHR flags = vk_graphics_pipeline_create_flags(ci);
   if (flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR)
      return create_graphics_pipeline_library(dev, cache_handle, ci, alloc, out);

   const int64_t start = os_time_get_nano();
   VK_FROM_HANDLE(vk_pipeline_layout, layout, ci->layout);
   struct vk_pipeline_cache *cache = pick_cache(dev, cache_handle);
   const VkPipelineLibraryCreateInfoKHR *libs =
      vk_find_struct_const(ci->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
   struct stage stages[5];
   struct stage *vs = NULL, *fs = NULL, *gs = NULL, *tcs = NULL, *tes = NULL;
   struct mali_gs_shaders *gs_shaders = NULL;
   struct mali_tess_shaders *tess_shaders = NULL;
   /* The fragment shader that only clips (clip_fs_compile), if needed. */
   struct stage clip = {0};
   uint32_t stage_count = 0;
   VkResult result;

   *out = VK_NULL_HANDLE;

   struct vk_graphics_pipeline_all_state all;
   struct vk_graphics_pipeline_state state = {0};

   if (libs) {
      for (uint32_t i = 0; i < libs->libraryCount; i++) {
         VK_FROM_HANDLE(vk_pipeline, vp, libs->pLibraries[i]);
         struct mali_graphics_pipeline_library *lib = mali_graphics_pipeline_library(vp);
         vk_graphics_pipeline_state_merge(&state, &lib->state);
         if (!layout && lib->base.layout)
            layout = lib->base.layout;
         for (uint32_t j = 0; j < lib->stage_count; j++) {
            const struct mali_lib_stage *lst = &lib->stages[j];
            struct stage *dst = NULL;
            switch (lst->stage) {
            case VK_SHADER_STAGE_VERTEX_BIT:
               if (!vs) dst = vs = &stages[stage_count++];
               break;
            case VK_SHADER_STAGE_FRAGMENT_BIT:
               if (!fs) dst = fs = &stages[stage_count++];
               break;
#if MALI_WITH_POLY && PAN_ARCH >= 10
            case VK_SHADER_STAGE_GEOMETRY_BIT:
               if (!gs) dst = gs = &stages[stage_count++];
               break;
            case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
               if (!tcs) dst = tcs = &stages[stage_count++];
               break;
            case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
               if (!tes) dst = tes = &stages[stage_count++];
               break;
#endif
            default:
               break;
            }
            if (!dst)
               continue;
            memset(dst, 0, sizeof(*dst));
            dst->keep_outputs = ~0ull;
            dst->rs = lst->rs;
            memcpy(dst->stage_hash, lst->stage_hash, sizeof(dst->stage_hash));
            dst->lib_nir = lst->nir;
            dst->lib_shader = lst->shader ? mali_shader_ref(lst->shader) : NULL;
            dst->has_fs_link = lst->has_fs_link;
            dst->fs_reads = lst->fs_reads;
            dst->fs_noperspective = lst->fs_noperspective;
         }
      }
   }

   for (uint32_t i = 0; i < ci->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *si = &ci->pStages[i];
      if (vk_pipeline_shader_stage_is_null(si))
         continue;
      switch (si->stage) {
      case VK_SHADER_STAGE_VERTEX_BIT:
         if (!vs) {
            vs = &stages[stage_count++];
            stage_init(dev, flags, ci->pNext, si, vs);
         }
         break;
      case VK_SHADER_STAGE_FRAGMENT_BIT:
         if (!fs) {
            fs = &stages[stage_count++];
            stage_init(dev, flags, ci->pNext, si, fs);
         }
         break;
#if MALI_WITH_POLY && PAN_ARCH >= 10
      case VK_SHADER_STAGE_GEOMETRY_BIT:
         if (!gs) {
            gs = &stages[stage_count++];
            stage_init(dev, flags, ci->pNext, si, gs);
         }
         break;
      case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
         if (!tcs) {
            tcs = &stages[stage_count++];
            stage_init(dev, flags, ci->pNext, si, tcs);
         }
         break;
      case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
         if (!tes) {
            tes = &stages[stage_count++];
            stage_init(dev, flags, ci->pNext, si, tes);
         }
         break;
#endif
      default:
         result = vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                            "shader stage 0x%x is not supported", si->stage);
         goto out;
      }
   }
   if (!vs) {
      result = vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                         "graphics pipeline without a vertex shader");
      goto out;
   }
   if (!tcs != !tes) {
      result = vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                         "tessellation needs both a control and an evaluation shader");
      goto out;
   }

   result = vk_graphics_pipeline_state_fill(&dev->vk, &state, ci, NULL, NULL, 0, &all,
                                            NULL, 0, NULL);
   if (result != VK_SUCCESS)
      goto out;

   /* The vertex shader is specialized on which generic varyings the fragment shader reads (a
    * vertex shader without a fragment stage writes none) and on which of them it
    * interpolates without perspective. The fragment stage's NIR is kept for its own
    * compile. */
   if (fs) {
      struct fs_link link;
      result = fs_link_info(dev, cache, flags, fs, &link);
      if (result != VK_SUCCESS)
         goto out;
      vs->keep_outputs = link.reads ? link.reads : ~0ull;   /* found none: keep every output */
      vs->noperspective = link.noperspective;
   } else {
      vs->keep_outputs = 0;
      vs->noperspective = 0;
   }

   /* Keys. */
   struct mesa_blake3 h;
   const uint32_t view_mask = state.mv ? state.mv->view_mask : 0;

   vs_compute_key(vs, layout, view_mask, vs->keep_outputs, vs->noperspective, vs->key);

#if MALI_WITH_POLY && PAN_ARCH >= 10
   /* A geometry shader: its shaders are compiled with the vertex
    * shader's, not looked up in the cache (mali_shader.c, "Geometry
    * shaders"); the draw's vertex shader is the rasterization shader. */
   if (gs && tes) {
      /* Tessellation with a geometry shader: both sets, compiled each time
       * (not in the pipeline cache, which keeps one set per key). */
      gs_shaders = vk_zalloc(&dev->vk.alloc, sizeof(*gs_shaders), 8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      tess_shaders = vk_zalloc(&dev->vk.alloc, sizeof(*tess_shaders), 8,
                               VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!gs_shaders || !tess_shaders) {
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto out;
      }
      if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR) {
         result = VK_PIPELINE_COMPILE_REQUIRED;
         goto out;
      }
      const int64_t tg_start = os_time_get_nano();
      _mesa_blake3_init(&h);
      _mesa_blake3_update(&h, "tg", 2);
      _mesa_blake3_update(&h, vs->stage_hash, sizeof(vs->stage_hash));
      _mesa_blake3_update(&h, tcs->stage_hash, sizeof(tcs->stage_hash));
      _mesa_blake3_update(&h, tes->stage_hash, sizeof(tes->stage_hash));
      _mesa_blake3_update(&h, gs->stage_hash, sizeof(gs->stage_hash));
      hash_layout(&h, layout);
      _mesa_blake3_update(&h, &view_mask, sizeof(view_mask));
      const uint32_t patch_size =
         state.ts && !BITSET_TEST(state.dynamic, MESA_VK_DYNAMIC_TS_PATCH_CONTROL_POINTS)
            ? state.ts->patch_control_points
            : 0;
      _mesa_blake3_update(&h, &patch_size, sizeof(patch_size));
      _mesa_blake3_update(&h, &vs->noperspective, sizeof(vs->noperspective));
      _mesa_blake3_final(&h, gs->key);
      memcpy(tes->key, gs->key, sizeof(gs->key));
      result = stage_to_nir(dev, flags, vs);
      if (result == VK_SUCCESS)
         result = stage_to_nir(dev, flags, tcs);
      if (result == VK_SUCCESS)
         result = stage_to_nir(dev, flags, tes);
      if (result == VK_SUCCESS)
         result = stage_to_nir(dev, flags, gs);
      if (result != VK_SUCCESS)
         goto out;
      const struct mali_shader_compile_info vs_info = {
         .nir = vs->nir, .rs = &vs->rs, .layout = layout, .state = &state,
      };
      const struct mali_shader_compile_info tcs_info = {
         .nir = tcs->nir, .rs = &tcs->rs, .layout = layout, .state = &state,
      };
      const struct mali_shader_compile_info tes_info = {
         .nir = tes->nir, .rs = &tes->rs, .layout = layout, .state = &state,
      };
      const struct mali_shader_compile_info gs_info = {
         .nir = gs->nir, .rs = &gs->rs, .layout = layout, .state = &state,
         .noperspective = vs->noperspective,
      };
      vs->nir = tcs->nir = tes->nir = gs->nir = NULL;
      result = MALI_PER_ARCH(shader_compile_tess_gs)(dev, &vs_info, &tcs_info, &tes_info, &gs_info,
                                                     gs->key, tess_shaders, gs_shaders);
      if (result != VK_SUCCESS)
         goto out;
      vs->shader = mali_shader_ref(gs_shaders->rast);
      MALI_PER_ARCH(meta_tess_warm)(dev, tess_shaders->mode == TESS_PRIMITIVE_ISOLINES ? 0
                                         : tess_shaders->mode == TESS_PRIMITIVE_QUADS ? 2
                                                                                      : 1);
      gs->duration_ns = os_time_get_nano() - tg_start;
   } else if (gs) {
      gs_shaders = vk_zalloc(&dev->vk.alloc, sizeof(*gs_shaders), 8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!gs_shaders) {
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto out;
      }
      const int64_t gs_start = os_time_get_nano();
      _mesa_blake3_init(&h);
      _mesa_blake3_update(&h, "gs", 2);
      _mesa_blake3_update(&h, vs->stage_hash, sizeof(vs->stage_hash));
      _mesa_blake3_update(&h, gs->stage_hash, sizeof(gs->stage_hash));
      hash_layout(&h, layout);
      _mesa_blake3_update(&h, &view_mask, sizeof(view_mask));
      _mesa_blake3_update(&h, &vs->noperspective, sizeof(vs->noperspective));
      _mesa_blake3_final(&h, gs->key);
      struct mali_shader **const gs_slots[] = {&gs_shaders->sw_vs, &gs_shaders->main,
                                               &gs_shaders->count, &gs_shaders->rast};
      static const unsigned gs_index[] = {0, 1, 2, 3};
      if (poly_set_lookup(dev, cache, gs->key, gs_shaders, sizeof(*gs_shaders), gs_slots,
                          gs_index, ARRAY_SIZE(gs_slots))) {
         vs->cache_hit = gs->cache_hit = true;
         goto gs_done;
      }
      if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR) {
         result = VK_PIPELINE_COMPILE_REQUIRED;
         goto out;
      }
      result = stage_to_nir(dev, flags, vs);
      if (result == VK_SUCCESS)
         result = stage_to_nir(dev, flags, gs);
      if (result != VK_SUCCESS)
         goto out;
      const struct mali_shader_compile_info vs_info = {
         .nir = vs->nir, .rs = &vs->rs, .layout = layout, .state = &state,
      };
      const struct mali_shader_compile_info gs_info = {
         .nir = gs->nir, .rs = &gs->rs, .layout = layout, .state = &state,
         .noperspective = vs->noperspective,
      };
      vs->nir = gs->nir = NULL;
      result = MALI_PER_ARCH(shader_compile_gs)(dev, &vs_info, &gs_info, gs->key, gs_shaders);
      if (result != VK_SUCCESS)
         goto out;
      poly_set_add(dev, cache, gs->key, gs_shaders, sizeof(*gs_shaders), gs_slots,
                   ARRAY_SIZE(gs_slots));
   gs_done:
      vs->shader = mali_shader_ref(gs_shaders->rast);
      gs->duration_ns = os_time_get_nano() - gs_start;
   } else if (tes) {
      tess_shaders = vk_zalloc(&dev->vk.alloc, sizeof(*tess_shaders), 8,
                               VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!tess_shaders) {
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto out;
      }
      const int64_t tess_start = os_time_get_nano();
      _mesa_blake3_init(&h);
      _mesa_blake3_update(&h, "ts", 2);
      _mesa_blake3_update(&h, vs->stage_hash, sizeof(vs->stage_hash));
      _mesa_blake3_update(&h, tcs->stage_hash, sizeof(tcs->stage_hash));
      _mesa_blake3_update(&h, tes->stage_hash, sizeof(tes->stage_hash));
      hash_layout(&h, layout);
      _mesa_blake3_update(&h, &view_mask, sizeof(view_mask));
      /* The control shader runs the vertex shader for its patch's inputs
       * when the patch size is known here (mali_shader.c fuse_vs_tcs), so
       * the size is part of the shaders; 0 when it is dynamic, as there. */
      const uint32_t patch_size =
         state.ts && !BITSET_TEST(state.dynamic, MESA_VK_DYNAMIC_TS_PATCH_CONTROL_POINTS)
            ? state.ts->patch_control_points
            : 0;
      _mesa_blake3_update(&h, &patch_size, sizeof(patch_size));
      _mesa_blake3_update(&h, &vs->noperspective, sizeof(vs->noperspective));
      _mesa_blake3_final(&h, tes->key);
      struct mali_shader **const ts_slots[] = {&tess_shaders->sw_vs, &tess_shaders->tcs,
                                               &tess_shaders->tes};
      static const unsigned ts_index[] = {0, 4, 5};
      if (poly_set_lookup(dev, cache, tes->key, tess_shaders, sizeof(*tess_shaders), ts_slots,
                          ts_index, ARRAY_SIZE(ts_slots))) {
         vs->cache_hit = tcs->cache_hit = tes->cache_hit = true;
         goto tess_done;
      }
      if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR) {
         result = VK_PIPELINE_COMPILE_REQUIRED;
         goto out;
      }
      result = stage_to_nir(dev, flags, vs);
      if (result == VK_SUCCESS)
         result = stage_to_nir(dev, flags, tcs);
      if (result == VK_SUCCESS)
         result = stage_to_nir(dev, flags, tes);
      if (result != VK_SUCCESS)
         goto out;
      const struct mali_shader_compile_info vs_info = {
         .nir = vs->nir, .rs = &vs->rs, .layout = layout, .state = &state,
      };
      const struct mali_shader_compile_info tcs_info = {
         .nir = tcs->nir, .rs = &tcs->rs, .layout = layout, .state = &state,
      };
      const struct mali_shader_compile_info tes_info = {
         .nir = tes->nir, .rs = &tes->rs, .layout = layout, .state = &state,
         .noperspective = vs->noperspective,
      };
      vs->nir = tcs->nir = tes->nir = NULL;
      result = MALI_PER_ARCH(shader_compile_tess)(dev, &vs_info, &tcs_info, &tes_info, tes->key,
                                                  tess_shaders);
      if (result != VK_SUCCESS)
         goto out;
      poly_set_add(dev, cache, tes->key, tess_shaders, sizeof(*tess_shaders), ts_slots,
                   ARRAY_SIZE(ts_slots));
   tess_done:
      vs->shader = mali_shader_ref(tess_shaders->tes);
      MALI_PER_ARCH(meta_tess_warm)(dev, tess_shaders->mode == TESS_PRIMITIVE_ISOLINES ? 0
                                         : tess_shaders->mode == TESS_PRIMITIVE_QUADS ? 2
                                                                                      : 1);
      tes->duration_ns = os_time_get_nano() - tess_start;
   } else
#endif
   {
      stage_lookup(dev, cache, vs);
      if (!vs->shader && vs->lib_shader && vs->noperspective == 0 &&
          !(flags & VK_PIPELINE_CREATE_2_LINK_TIME_OPTIMIZATION_BIT_EXT)) {
         vs->shader = mali_shader_ref(vs->lib_shader);
         vs->cache_hit = true;
      }
   }
   if (fs && vs->shader) {
      const uint64_t vs_keep = (vs->shader == vs->lib_shader) ? ~0ull : vs->keep_outputs;
      _mesa_blake3_init(&h);
      _mesa_blake3_update(&h, "fs", 2);
      _mesa_blake3_update(&h, fs->stage_hash, sizeof(fs->stage_hash));
      hash_layout(&h, layout);
      _mesa_blake3_update(&h, vs->stage_hash, sizeof(vs->stage_hash));
      _mesa_blake3_update(&h, &vs_keep, sizeof(vs_keep));
      if (gs)
         _mesa_blake3_update(&h, gs->stage_hash, sizeof(gs->stage_hash));
      if (tes) {
         _mesa_blake3_update(&h, tcs->stage_hash, sizeof(tcs->stage_hash));
         _mesa_blake3_update(&h, tes->stage_hash, sizeof(tes->stage_hash));
      }
      hash_fs_state(&h, dev, &state);
      _mesa_blake3_final(&h, fs->key);
      stage_lookup(dev, cache, fs);
   }

   if ((flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR) &&
       (!vs->shader || (fs && !fs->shader))) {
      result = VK_PIPELINE_COMPILE_REQUIRED;
      goto out;
   }

   if (!vs->shader) {
      result = stage_compile(dev, cache, flags, vs, layout, &state, NULL);
      if (result != VK_SUCCESS)
         goto out;
   }
   if (fs && !fs->shader) {
      if (!vs->lib_shader || vs->shader != vs->lib_shader) {
         const uint64_t vs_keep = vs->keep_outputs;
         _mesa_blake3_init(&h);
         _mesa_blake3_update(&h, "fs", 2);
         _mesa_blake3_update(&h, fs->stage_hash, sizeof(fs->stage_hash));
         hash_layout(&h, layout);
         _mesa_blake3_update(&h, vs->stage_hash, sizeof(vs->stage_hash));
         _mesa_blake3_update(&h, &vs_keep, sizeof(vs_keep));
         if (gs)
            _mesa_blake3_update(&h, gs->stage_hash, sizeof(gs->stage_hash));
         if (tes) {
            _mesa_blake3_update(&h, tcs->stage_hash, sizeof(tcs->stage_hash));
            _mesa_blake3_update(&h, tes->stage_hash, sizeof(tes->stage_hash));
         }
         hash_fs_state(&h, dev, &state);
         _mesa_blake3_final(&h, fs->key);
         stage_lookup(dev, cache, fs);
      }
      if (!fs->shader) {
         result = stage_compile(dev, cache, flags, fs, layout, &state, vs->shader);
         if (result != VK_SUCCESS)
            goto out;
      }
   }
   /* The vertex shader multiplies by W every varying the compiled fragment
    * shader divides by W. */
   assert(!fs || !(fs->shader->info.varyings.noperspective & ~vs->noperspective));
   if (!fs && vs_writes_clip_distances(vs->shader)) {
      clip_fs_key(dev, &state, vs->shader, clip.key);
      if (!stage_lookup(dev, cache, &clip)) {
         if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR) {
            result = VK_PIPELINE_COMPILE_REQUIRED;
            goto out;
         }
         result = clip_fs_compile(dev, cache, &state, vs->shader, &clip);
         if (result != VK_SUCCESS)
            goto out;
         /* Creation feedback counts it with the vertex stage. */
         vs->cache_hit = false;
         vs->duration_ns += clip.duration_ns;
      }
   }

   struct mali_graphics_pipeline *p =
      vk_pipeline_zalloc(&dev->vk, &graphics_pipeline_ops,
                         VK_PIPELINE_BIND_POINT_GRAPHICS, flags, alloc, sizeof(*p));
   if (!p) {
      result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto out;
   }
   p->base.vk.stages = state.shader_stages;
   if (layout)
      p->base.layout = vk_pipeline_layout_ref(layout);
   p->vs = vs->shader;
   vs->shader = NULL;
   p->gs = gs_shaders;
   gs_shaders = NULL;
   p->tess = tess_shaders;
#if MALI_WITH_POLY && PAN_ARCH >= 10
   if (tess_shaders && tess_shaders->const_levels) {
      const struct mali_tess_shaders *t = tess_shaders;
      struct mali_tess_pattern *pat = vk_zalloc(&dev->vk.alloc, sizeof(*pat), 8,
                                                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      const unsigned domain = t->mode == TESS_PRIMITIVE_ISOLINES ? 0
                              : t->mode == TESS_PRIMITIVE_QUADS  ? 2
                                                                 : 1;
      const unsigned part = t->spacing == TESS_SPACING_EQUAL ? POLY_TESS_PARTITIONING_INTEGER
                            : t->spacing == TESS_SPACING_FRACTIONAL_ODD
                               ? POLY_TESS_PARTITIONING_FRACTIONAL_ODD
                               : POLY_TESS_PARTITIONING_FRACTIONAL_EVEN;
      if (pat && mali_tess_pattern_build(pat, domain, part, t->points, t->levels)) {
         p->tess_pattern = pat;
      } else if (pat) {
         vk_free(&dev->vk.alloc, pat);
      }
   }
#endif
   tess_shaders = NULL;
   if (fs) {
      p->fs = fs->shader;
      fs->shader = NULL;
   }
   if (clip.shader) {
      p->fs = clip.shader;
      clip.shader = NULL;
   }

   /* The static state, and the words baked from it. */
   BITSET_COPY(p->dynamic, state.dynamic);
   vk_dynamic_graphics_state_init(&p->state);
   p->state.vi = &p->vi;
   p->state.ms.sample_locations = &p->sl;
   vk_dynamic_graphics_state_fill(&p->state, &state);
   if (state.rp)
      p->rp = *state.rp;

   p->baked.uses_dynamic_state = baked_words_use_dynamic_state(state.dynamic);
   const struct mali_gfx_pack_input pack = {
      .dyn = &p->state,
      .rp = &p->rp,
      .vs = p->vs,
      .fs = p->fs,
      .view_mask = view_mask,
#if MALI_WITH_POLY && PAN_ARCH >= 10
      .has_gs = p->gs != NULL,
      .gs_prim = p->gs ? p->gs->info.mode : 0,
      .has_tess = p->tess != NULL,
      .tess_prim = p->tess ? tess_prim(p->tess) : 0,
      .tess_ccw = p->tess && p->tess->ccw,
#endif
   };
   MALI_PER_ARCH(gfx_pack_state)(&pack, &p->baked);
   MALI_PER_ARCH(blend_shaders_prepare)(dev, p);

   result = fill_bind(dev, p);
   if (result != VK_SUCCESS) {
      graphics_pipeline_destroy(&dev->vk, &p->base.vk, alloc);
      goto out;
   }
   /* Robust vertex input (robustBufferAccess, or the pipeline's
    * robustness): the v9 draw keeps its index reads inside the bound
    * index buffer (mali_jm_cmd_draw.c draw_clamped). */
   p->bind.robust_indices =
      vs->rs.vertex_inputs != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;

   *out = vk_pipeline_to_handle(&p->base.vk);
   result = VK_SUCCESS;

out:
#if MALI_WITH_POLY && PAN_ARCH >= 10
   if (gs_shaders) {
      MALI_PER_ARCH(gs_shaders_unref)(dev, gs_shaders);
      vk_free(&dev->vk.alloc, gs_shaders);
   }
   if (tess_shaders) {
      MALI_PER_ARCH(tess_shaders_unref)(dev, tess_shaders);
      vk_free(&dev->vk.alloc, tess_shaders);
   }
#endif
   write_feedback(ci->pNext, stages, stage_count, cache_handle != VK_NULL_HANDLE,
                  os_time_get_nano() - start);
   for (uint32_t i = 0; i < stage_count; i++)
      stage_finish(dev, &stages[i]);
   stage_finish(dev, &clip);
   return result;
}

/* ---------------------------------------------------------------------- */
/* Compute                                                                 */

static VkResult
create_compute_pipeline(struct mali_device *dev, VkPipelineCache cache_handle,
                        const VkComputePipelineCreateInfo *ci,
                        const VkAllocationCallbacks *alloc, VkPipeline *out)
{
   const int64_t start = os_time_get_nano();
   const VkPipelineCreateFlags2KHR flags = vk_compute_pipeline_create_flags(ci);
   VK_FROM_HANDLE(vk_pipeline_layout, layout, ci->layout);
   struct vk_pipeline_cache *cache = pick_cache(dev, cache_handle);
   struct stage cs;
   VkResult result;

   *out = VK_NULL_HANDLE;

   stage_init(dev, flags, ci->pNext, &ci->stage, &cs);

   struct mesa_blake3 h;
   _mesa_blake3_init(&h);
   _mesa_blake3_update(&h, "cs", 2);
   _mesa_blake3_update(&h, cs.stage_hash, sizeof(cs.stage_hash));
   hash_layout(&h, layout);
   _mesa_blake3_final(&h, cs.key);

   stage_lookup(dev, cache, &cs);

   if (!cs.shader) {
      if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR) {
         result = VK_PIPELINE_COMPILE_REQUIRED;
         goto out;
      }
      result = stage_compile(dev, cache, flags, &cs, layout, NULL, NULL);
      if (result != VK_SUCCESS)
         goto out;
   }

   struct mali_compute_pipeline *p =
      vk_pipeline_zalloc(&dev->vk, &compute_pipeline_ops,
                         VK_PIPELINE_BIND_POINT_COMPUTE, flags, alloc, sizeof(*p));
   if (!p) {
      result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto out;
   }
   p->base.vk.stages = VK_SHADER_STAGE_COMPUTE_BIT;
   if (layout)
      p->base.layout = vk_pipeline_layout_ref(layout);
   p->cs = cs.shader;
   cs.shader = NULL;

   *out = vk_pipeline_to_handle(&p->base.vk);
   result = VK_SUCCESS;

out:
   write_feedback(ci->pNext, &cs, 1, cache_handle != VK_NULL_HANDLE,
                  os_time_get_nano() - start);
   stage_finish(dev, &cs);
   return result;
}

/* ---------------------------------------------------------------------- */
/* Entry points                                                            */

/*
 * The multi-create rules of the spec: every handle is written, failures
 * are VK_NULL_HANDLE, the first error is returned, and
 * EARLY_RETURN_ON_FAILURE stops at the first failure.
 */
#define CREATE_PIPELINES(create_fn, infos, count, flags_fn)                    \
   VkResult result = VK_SUCCESS;                                               \
   uint32_t i = 0;                                                             \
   for (; i < (count); i++) {                                                  \
      VkResult r = create_fn(dev, pipelineCache, &(infos)[i], pAllocator,      \
                             &pPipelines[i]);                                  \
      if (r == VK_SUCCESS)                                                     \
         continue;                                                             \
      if (result == VK_SUCCESS)                                                \
         result = r;                                                           \
      if (flags_fn(&(infos)[i]) &                                              \
          VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR) {              \
         i++;                                                                  \
         break;                                                                \
      }                                                                        \
   }                                                                           \
   for (; i < (count); i++)                                                    \
      pPipelines[i] = VK_NULL_HANDLE;                                          \
   return result;

VKAPI_ATTR VkResult VKAPI_CALL
MALI_PER_ARCH(CreateGraphicsPipelines)(VkDevice _device, VkPipelineCache pipelineCache,
                                       uint32_t createInfoCount,
                                       const VkGraphicsPipelineCreateInfo *pCreateInfos,
                                       const VkAllocationCallbacks *pAllocator,
                                       VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   CREATE_PIPELINES(create_graphics_pipeline, pCreateInfos, createInfoCount,
                    vk_graphics_pipeline_create_flags)
}

VKAPI_ATTR VkResult VKAPI_CALL
MALI_PER_ARCH(CreateComputePipelines)(VkDevice _device, VkPipelineCache pipelineCache,
                                      uint32_t createInfoCount,
                                      const VkComputePipelineCreateInfo *pCreateInfos,
                                      const VkAllocationCallbacks *pAllocator,
                                      VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(mali_device, dev, _device);
   CREATE_PIPELINES(create_compute_pipeline, pCreateInfos, createInfoCount,
                    vk_compute_pipeline_create_flags)
}
