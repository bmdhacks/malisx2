/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * The setup kernels of an indirect draw with a geometry shader or with
 * tessellation (mali_tess.cl mali_gs_setup_indirect and
 * mali_tess_setup_indirect, recorded by mali_cmd_draw.c). One invocation
 * reads the draw's command and does on the GPU what a direct draw does on
 * the CPU with its counts: it fills in libpoly's parameter blocks, takes
 * the vertex shader's output buffer (and the geometry shader's index
 * buffer, or the control shader's outputs) from libpoly's heap, writes the
 * workgroup counts of the compute jobs that follow and the command of the
 * rasterization draw, and stores the first vertex and the base instance
 * where the compute shaders read them. Shared by the OpenCL C kernels and
 * the driver.
 */

#ifndef MALI_POLY_INDIRECT_H
#define MALI_POLY_INDIRECT_H

/* Bytes between two attribute descriptors of a driver set, and the byte
 * of an attribute descriptor that holds its offset. */
#define MALI_POLY_ATTRIB_STRIDE 32
#define MALI_POLY_ATTRIB_OFFSET_WORD 8

/* The rows of mali_poly_indirect::grid. */
#define MALI_POLY_GRID_VS 0      /* the vertex shader */
#define MALI_POLY_GRID_STAGE 1   /* the geometry or control shader */
#define MALI_POLY_GRID_COUNT 2   /* the tessellator's counting pass */
#define MALI_POLY_GRID_WRITE 3   /* the tessellator's index pass */

struct mali_poly_indirect {
   /* The application's VkDrawIndirectCommand or
    * VkDrawIndexedIndirectCommand, and its count buffer (0 without one). */
   uint64_t draw;
   uint64_t count;
   /* struct poly_vertex_params, and struct poly_geometry_params or
    * struct poly_tess_params: their per-draw fields are written here. */
   uint64_t vp;
   uint64_t params;
   uint64_t heap;               /* struct poly_heap */
   uint64_t index_buffer;       /* the bound index buffer, if indexed */
   uint64_t sink;               /* where an out-of-range index buffer points */
   uint64_t vs_outputs;         /* VARYING_BIT_* the vertex shader stores */
   /* The FAU word holding first_vertex and base_instance of the two
    * compute shaders' FAU blocks, 0 for a shader that reads neither. */
   uint64_t sysvals[2];
   /* The offset word of attribute 0 in the driver set of the shader that
    * reads the attributes. */
   uint64_t attribs;

   /* Written by the kernel: the workgroup counts of the compute jobs
    * (MALI_POLY_GRID_*; 0 for a job that does not run), and the
    * rasterization draw (VkDrawIndexedIndirectCommand's five words, or
    * VkDrawIndirectCommand's four). With tessellation the draw is the
    * tessellator's (poly_tess_params::out_draws). */
   uint32_t grid[4][4];
   uint32_t draw_out[5];

   uint32_t index_size_B;       /* 0 for a draw without indices */
   uint32_t index_buffer_range_el;
   uint32_t draw_index;         /* this command's index in the draw */
   uint32_t max_draws;
   /* The input topology (enum mesa_prim) with a geometry shader; the
    * input patch size with tessellation. */
   uint32_t prim;
   uint32_t shape;              /* enum poly_gs_shape */
   uint32_t max_indices;
   uint32_t fused_slots;        /* mali_gs_shaders::fused_slots */
   uint32_t tcs_stride;         /* bytes of control shader output a patch */
   /* Per-instance attributes: attribute i's offset is
    * attrib_offset[i] + firstInstance * attrib_stride[i]. */
   uint32_t attrib_mask;
   uint32_t attrib_offset[16];
   uint32_t attrib_stride[16];
   uint32_t _pad;
};

#endif
