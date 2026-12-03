# Experiment 07 acceleration snapshot

This scoped snapshot records the safe recovery implementation and aggregate results. It contains source code, configurations, and anonymized metrics only. It excludes source images, image fingerprints, labels, patient identifiers, model weights, generated volumes, caches, and runtime logs.

The current high value queue is G4-B. A single NCCT derived TotalSegmentator prior process is resumably generating the Train158 aorta prior. The existing PPU1 safe runner waits on that queue, then builds a fingerprinted disk cache and warm starts five ROI weighted residual refinement epochs. The cache and training stages now write progress fields that the resource guard reads.

At the latest local checkpoint, 126 of 158 prior masks had complete QC records. The latest case timing mean was about 70 seconds. The current container memory sample was about 34 percent of the effective cgroup limit, disk use was about 67 percent, and cgroup failcnt and oom_kill were zero. These are runtime values and remain in the local report and state files.

The fixed five weight classifier comparison remains Val40 selected. The equal average of matched G1 and G4 probabilities was retained as a finite development comparison. Its old Test200 fixed threshold 0.5 aggregate is recorded in `results/equal_average_val40_threshold_test200.json`. It was not selected from Test200 labels.

G3 nnU Net Translation, five fold OOF, multiseed runs, and broad search remain deferred while the active G4-B queue and final freeze are completed.


The PPU1 endpoint verification was released after approximately nine minutes without a completed case file and low utilization. Existing single case and Test200 geometry checks remain the retained evidence. The corrected queue gates matched classifier and Test200 work on a fixed Val40 ROI improvement, and it no longer starts Test200 unconditionally.
