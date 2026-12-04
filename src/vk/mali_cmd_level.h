/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */
#ifndef MALI_CMD_LEVEL_H
#define MALI_CMD_LEVEL_H

struct vk_device_dispatch_table;

/* Secondary command buffers (gen_cmd_level.py, mali_cmd_level.c in the
 * build directory). For every vkCmd* command that direct resolves, put in
 * table the entry point that records the command into a secondary command
 * buffer's vk_cmd_queue and calls direct's function for a primary. direct
 * is the device's command_dispatch_table: the functions a primary runs and
 * a secondary's queue is replayed into. */
void mali_cmd_level_dispatch(struct vk_device_dispatch_table *table,
                             const struct vk_device_dispatch_table *direct);

#endif
