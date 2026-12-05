# E07-E11 storage cleanup audit

Audit time: 2026-12-05T13:30:05+0800

The five experiment roots contain 27,705 regular files. No active task was found in the historical registries. The running E07 resource guard has no registered active task and its open files are limited to its monitor and log.

The conservative deletion plan contains 1,886 individual files and 33.094 GiB of allocated blocks before hard-link accounting.

Every planned object has a pre-delete SHA256, inode/link count, open-file check, textual reference scan, and a reason. Objects with an open descriptor or a protected dependency are held. E09 candidate_0600/candidate_0750 evaluation inputs, E10 G5 candidate_0600, incomplete E10 G5 latest.pt, failed E07 recovery checkpoints, formal best weights, historical results, caches, and generated images are retained.

The deletion step must consume deletion_plan.csv one file at a time and verify the pre-delete stat and SHA256 immediately before unlink. No experiment directory is removed recursively.

## Executed cleanup and post audit

The deletion plan was executed on 2026-12-05 after the pre-delete checks. Each row was rechecked for regular-file type, byte size, SHA256, open descriptors, and hard-link state immediately before unlink.

- Planned files: 1,886
- Deleted files: 1,886
- Held files: 0
- Deleted logical bytes: 35,529,743,990
- Allocated bytes summed by filename before hard-link accounting: 35,534,176,256 bytes, 33.094 GiB
- /model available bytes at deletion start: 704,678,551,552
- /model available bytes after deletion: 736,739,196,928
- Post-cleanup df was rechecked at approximately 733,235,486,720 available bytes.
- No deleted file had an open descriptor. No active training or inference task was present.
- The E07 resource guard PID 381872 remained active. The task registry had zero active entries and its only project file descriptors were the monitor and log.

Directory usage before and after cleanup, in bytes:

| Experiment | Before | After | Released |
|---|---:|---:|---:|
| E07 | 180,407,730,176 | 180,328,169,472 | 79,560,704 |
| E08 | 49,938,984,960 | 49,841,094,656 | 97,890,304 |
| E09 | 40,453,697,536 | 40,369,168,384 | 84,529,152 |
| E10 | 81,618,661,376 | 74,677,092,352 | 6,941,569,024 |
| E11 | 66,947,067,904 | 42,086,330,368 | 24,860,737,536 |

The protected dependency manifest contains 26 formal assets. Their SHA256 values were recalculated after cleanup and all matched the pre-cleanup values. Final selection references have no missing paths. The remaining incomplete E10 G5 latest.pt, E09 Dev198 evaluation candidates, failed recovery checkpoints, formal best weights, required caches, audit manifests, historical results, and generated images were retained where the dependency audit did not prove them removable.

No Test80 path was read or used. This cleanup changed only individually audited deletable files and did not modify E07-E11 formal results, configurations, historical models, or training records.

## 删除空间口径与补充审计

实测 /model 可用空间由 **704,678,551,552 bytes（656.28 GiB）** 增至 **736,739,196,928 bytes（686.14 GiB）**，净增 **32,060,645,376 bytes（29.86 GiB）**。33.094 GiB 为逐文件名的分配块合计，其中六个候选路径与保留权重共享 inode，3,469,004,800 bytes 仍由保留文件占用。扣除硬链接后，删除对象独占的分配块为 32,065,171,456 bytes。文件系统可用空间还受同盘其他写入影响。

删除类型为 1,824 个可从源码重建的 Python 字节码、22 个完成训练的 latest.pt、40 个固定步数候选权重。逐文件路径、字节、SHA256、关联记录和执行状态见 deletion_plan.csv 与 deletion_execution.jsonl。

之后的只读复核检查了 /proc 下的文件描述符和映射、六个被移除硬链接路径的保留 inode、677 个软链接（含六个跨实验链接）、全部受保护权重和配置引用。未发现清理对象仍被打开或映射，也未发现损坏链接。守护进程有新监控记录，各历史任务登记表均无活动任务。删除前日志能证明在 unlink 前核对了文件描述符。内存映射核对来自后续快照，无法回溯到每次 unlink 前的状态。

同一轮只读复核按文件长度与分段指纹筛选后，用完整 SHA256 确认了 334 组内容相同但 inode 不同的文件。主要大文件关联 E09/E11 正式推理验收记录或 E10 双卡一致性验证，按路径保留。E11 淘汰的 G1-C/G1-D 小型权重仍被生成候选审计引用。E08 未完整训练的 fusion_C 及 E10 未完成的 G5 恢复权重也继续保留。补充复核没有再删除 E07–E11 文件。

机器可读证据位于 `/model/ISCDM-2026/maintenance/cleanup_20261205/post_cleanup_reconciliation.json`。本轮删除执行完成。删除前逐文件 maps 审计缺口列为 COMPLETE_WITH_LIMITATIONS。
