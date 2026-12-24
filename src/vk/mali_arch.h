/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * Per-arch symbol naming, so a function compiled once per GPU architecture
 * gets a distinct linker symbol instead of colliding with its other-arch
 * copy in the same .so. Mirrors panvk's panvk_per_arch()/panvk_macros.h.
 *
 * MALI_PER_ARCH() needs PAN_ARCH (the same precondition genxml/gen_macros.h
 * has); the declaration and dispatch helpers below do not, so headers that
 * code compiled once also includes can use them.
 */

/* Outside the include guard: a translation unit compiled once may get
 * PAN_ARCH only after a first include (from mali_cs.h), and a later
 * include then defines MALI_PER_ARCH. */
#if defined(PAN_ARCH) && !defined(MALI_PER_ARCH)
#if PAN_ARCH == 7
#define MALI_PER_ARCH(name) mali_v7_##name
#elif PAN_ARCH == 9
#define MALI_PER_ARCH(name) mali_v9_##name
#elif PAN_ARCH == 10
#define MALI_PER_ARCH(name) mali_v10_##name
#elif PAN_ARCH == 11
#define MALI_PER_ARCH(name) mali_v11_##name
#elif PAN_ARCH == 12
#define MALI_PER_ARCH(name) mali_v12_##name
#elif PAN_ARCH == 13
#define MALI_PER_ARCH(name) mali_v13_##name
#else
#error "no per-arch naming for this PAN_ARCH"
#endif
#endif

/*
 * The job-manager back half is built at PAN_ARCH 7 and 9 into one driver,
 * so its own functions (mali_jm.h, the JM section of mali_measure.h) get
 * the arch's prefix too: mali_v7_jm_* and mali_v9_jm_*. Code built once
 * calls them through mali_jm_arch_dispatch.
 */
#if defined(PAN_ARCH) && PAN_ARCH < 10 && !defined(MALI_JM_NAMES)
#define MALI_JM_NAMES
#define mali_jm_build_abort MALI_PER_ARCH(jm_build_abort)
#define mali_jm_build_atom MALI_PER_ARCH(jm_build_atom)
#define mali_jm_build_begin MALI_PER_ARCH(jm_build_begin)
#define mali_jm_build_end MALI_PER_ARCH(jm_build_end)
#define mali_jm_build_join_all MALI_PER_ARCH(jm_build_join_all)
#define mali_jm_cmd_add_batch MALI_PER_ARCH(jm_cmd_add_batch)
#define mali_jm_cmd_add_job MALI_PER_ARCH(jm_cmd_add_job)
#define mali_jm_cmd_add_job_at MALI_PER_ARCH(jm_cmd_add_job_at)
#define mali_jm_cmd_barrier MALI_PER_ARCH(jm_cmd_barrier)
#define mali_jm_cmd_batch MALI_PER_ARCH(jm_cmd_batch)
#define mali_jm_cmd_batch_close MALI_PER_ARCH(jm_cmd_batch_close)
#define mali_jm_cmd_dep_crc MALI_PER_ARCH(jm_cmd_dep_crc)
#define mali_jm_cmd_event MALI_PER_ARCH(jm_cmd_event)
#define mali_jm_cmd_frag MALI_PER_ARCH(jm_cmd_frag)
#define mali_jm_cmd_mark_frag_transfer MALI_PER_ARCH(jm_cmd_mark_frag_transfer)
#define mali_jm_cmd_note_reset MALI_PER_ARCH(jm_cmd_note_reset)
#define mali_jm_cmd_pass_images MALI_PER_ARCH(jm_cmd_pass_images)
#define mali_jm_cmd_pass_split MALI_PER_ARCH(jm_cmd_pass_split)
#define mali_jm_cmd_prepare_submit MALI_PER_ARCH(jm_cmd_prepare_submit)
#define mali_jm_cmd_transfer_needs_frag MALI_PER_ARCH(jm_cmd_transfer_needs_frag)
#define mali_jm_cmd_transfer_waits_frag MALI_PER_ARCH(jm_cmd_transfer_waits_frag)
#define mali_jm_cmd_vtc MALI_PER_ARCH(jm_cmd_vtc)
#define mali_jm_cmd_vtc_draw MALI_PER_ARCH(jm_cmd_vtc_draw)
#define mali_jm_cmd_vtc_value MALI_PER_ARCH(jm_cmd_vtc_value)
#define mali_jm_cmd_vtc_transfer MALI_PER_ARCH(jm_cmd_vtc_transfer)
#define mali_jm_cmd_write_value MALI_PER_ARCH(jm_cmd_write_value)
#define mali_jm_drain_locked MALI_PER_ARCH(jm_drain_locked)
#define mali_jm_draw_tmpl_init MALI_PER_ARCH(jm_draw_tmpl_init)
#define mali_jm_heap_finish MALI_PER_ARCH(jm_heap_finish)
#define mali_jm_heap_init MALI_PER_ARCH(jm_heap_init)
#define mali_jm_heap_note_submit MALI_PER_ARCH(jm_heap_note_submit)
#define mali_jm_heap_take MALI_PER_ARCH(jm_heap_take)
#define mali_jm_measure_begin MALI_PER_ARCH(jm_measure_begin)
#define mali_jm_measure_capture_atoms MALI_PER_ARCH(jm_measure_capture_atoms)
#define mali_jm_measure_capture_begin MALI_PER_ARCH(jm_measure_capture_begin)
#define mali_jm_measure_capture_end MALI_PER_ARCH(jm_measure_capture_end)
#define mali_jm_measure_cmd_create MALI_PER_ARCH(jm_measure_cmd_create)
#define mali_jm_measure_cmd_destroy MALI_PER_ARCH(jm_measure_cmd_destroy)
#define mali_jm_measure_cmd_reset MALI_PER_ARCH(jm_measure_cmd_reset)
#define mali_jm_measure_end MALI_PER_ARCH(jm_measure_end)
#define mali_jm_measure_info MALI_PER_ARCH(jm_measure_info)
#define mali_jm_measure_reached MALI_PER_ARCH(jm_measure_reached)
#define mali_jm_measure_shader MALI_PER_ARCH(jm_measure_shader)
#define mali_jm_overlap_note_wait MALI_PER_ARCH(jm_overlap_note_wait)
#define mali_jm_measure_submit MALI_PER_ARCH(jm_measure_submit)
#define mali_jm_sync_file_finish MALI_PER_ARCH(jm_sync_file_finish)
#define mali_jm_wait_locked MALI_PER_ARCH(jm_wait_locked)
#endif

/*
 * The command-stream (CSF) back half is built at PAN_ARCH 10 to 13 into one
 * driver too, so its own functions (mali_cmd_buffer.h, mali_queue.h, the CSF
 * section of mali_measure.h) get the arch's prefix as well: mali_v10_* to
 * mali_v13_*. Code built once calls them through mali_csf_arch_dispatch.
 */
#if defined(PAN_ARCH) && PAN_ARCH >= 10 && !defined(MALI_CSF_NAMES)
#define MALI_CSF_NAMES
#define mali_cmd_add_deps MALI_PER_ARCH(cmd_add_deps)
#define mali_cmd_buffer_ops MALI_PER_ARCH(cmd_buffer_ops)
#define mali_cmd_buffer_span MALI_PER_ARCH(cmd_buffer_span)
#define mali_cmd_buffer_subqueue_mask MALI_PER_ARCH(cmd_buffer_subqueue_mask)
#define mali_cmd_compute_flush_waits MALI_PER_ARCH(cmd_compute_flush_waits)
#define mali_cmd_emit_barrier MALI_PER_ARCH(cmd_emit_barrier)
#define mali_cmd_frag_flush_pending MALI_PER_ARCH(cmd_frag_flush_pending)
#define mali_csf_device_finish MALI_PER_ARCH(csf_device_finish)
#define mali_csf_device_init MALI_PER_ARCH(csf_device_init)
#define mali_csf_queue_finish MALI_PER_ARCH(csf_queue_finish)
#define mali_csf_queue_init MALI_PER_ARCH(csf_queue_init)
#define mali_device_check_status MALI_PER_ARCH(device_check_status)
#define mali_idvs_bit55 MALI_PER_ARCH(idvs_bit55)
#define mali_measure_begin MALI_PER_ARCH(measure_begin)
#define mali_measure_capture_begin MALI_PER_ARCH(measure_capture_begin)
#define mali_measure_capture_end MALI_PER_ARCH(measure_capture_end)
#define mali_measure_capture_ring MALI_PER_ARCH(measure_capture_ring)
#define mali_measure_cmd_create MALI_PER_ARCH(measure_cmd_create)
#define mali_measure_cmd_destroy MALI_PER_ARCH(measure_cmd_destroy)
#define mali_measure_cmd_reset MALI_PER_ARCH(measure_cmd_reset)
#define mali_measure_end MALI_PER_ARCH(measure_end)
#define mali_measure_extra MALI_PER_ARCH(measure_extra)
#define mali_measure_info MALI_PER_ARCH(measure_info)
#define mali_measure_shader MALI_PER_ARCH(measure_shader)
#define mali_measure_submit MALI_PER_ARCH(measure_submit)
#define mali_queue_submit MALI_PER_ARCH(queue_submit)
#endif

#ifndef MALI_ARCH_H
#define MALI_ARCH_H

/*
 * Declares every arch's variant of a per-arch function:
 *    MALI_PER_ARCH_DECL(void, pack_dummy_sampler, (void *out));
 * declares mali_v7_pack_dummy_sampler, mali_v9_pack_dummy_sampler and so on
 * to mali_v13_pack_dummy_sampler.
 * Per-arch code calls its own with MALI_PER_ARCH(name)(...), code compiled
 * once picks one with mali_arch_dispatch.
 */
#define MALI_PER_ARCH_DECL(ret, name, params)                                  \
   ret mali_v7_##name params;                                                  \
   ret mali_v9_##name params;                                                  \
   ret mali_v10_##name params;                                                 \
   ret mali_v11_##name params;                                                 \
   ret mali_v12_##name params;                                                 \
   ret mali_v13_##name params

/* The same for a function of the command-stream back half, which is built
 * at PAN_ARCH 10 to 13 only. */
#define MALI_PER_CSF_ARCH_DECL(ret, name, params)                              \
   ret mali_v10_##name params;                                                 \
   ret mali_v11_##name params;                                                 \
   ret mali_v12_##name params;                                                 \
   ret mali_v13_##name params

/* The same for a function of the job-manager back half, which is built at
 * PAN_ARCH 7 and 9 only. */
#define MALI_PER_JM_ARCH_DECL(ret, name, params)                               \
   ret mali_v7_##name params;                                                  \
   ret mali_v9_##name params

/*
 * For code compiled once (not per arch): call the variant that matches a
 * device found at runtime to have this arch. Only for cold paths (device
 * creation, pipeline-cache import, sync-type and image-layout choices);
 * never on the per-draw path, which reaches the right variant directly
 * through the device's dispatch table.
 */
#define mali_arch_dispatch(arch, name, ...)                                    \
   ((arch) == 7 ? mali_v7_##name(__VA_ARGS__)                                  \
    : (arch) == 9 ? mali_v9_##name(__VA_ARGS__)                                \
    : (arch) == 10 ? mali_v10_##name(__VA_ARGS__)                              \
    : (arch) == 12 ? mali_v12_##name(__VA_ARGS__)                              \
    : (arch) == 13 ? mali_v13_##name(__VA_ARGS__)                              \
    : mali_v11_##name(__VA_ARGS__))

/* The same for the command-stream back half's own functions (arch 10 to
 * 13). */
#define mali_csf_arch_dispatch(arch, name, ...)                                \
   ((arch) == 10   ? mali_v10_##name(__VA_ARGS__)                              \
    : (arch) == 12 ? mali_v12_##name(__VA_ARGS__)                              \
    : (arch) == 13 ? mali_v13_##name(__VA_ARGS__)                              \
                   : mali_v11_##name(__VA_ARGS__))

/* The same for the job-manager back half's own functions (arch 7 or 9). */
#define mali_jm_arch_dispatch(arch, name, ...)                                 \
   ((arch) == 7 ? mali_v7_##name(__VA_ARGS__) : mali_v9_##name(__VA_ARGS__))

/* Whether a device of this arch runs on the job-manager back half. */
#define mali_arch_is_jm(arch) ((arch) == 7 || (arch) == 9)

/* Whether a device of this arch runs on the command-stream back half. */
#define mali_arch_is_csf(arch) ((arch) >= 10 && (arch) <= 13)

#endif
