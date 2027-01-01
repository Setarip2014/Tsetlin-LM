# Project Apollo — Systems Architecture (April Baseline)

## Datastore & Analytics
Back in April, engineering deployed Project Apollo's primary analytical datastore on PostgreSQL 16 running on dedicated bare-metal nodes in Seattle. Nightly parquet snapshots are mirrored to cold archival buckets every six hours for disaster recovery.

## Edge Compute Cluster
Compute Cluster Prism currently runs inside our Boston colocation facility, serving low-latency inference traffic for East Coast research workloads. All bare-metal hosts at Facility Nimbus are standardized on Ubuntu 24.04 LTS.

## Telemetry Pipeline
Station Polaris ingests high-volume hardware telemetry as newline-delimited JSON files before compacting them into hourly batches. Autonomous warehouse Drone Zephyr navigates aisles using short-range millimeter-wave Radar pods.
