"""Toy worker for tests/test_hardware.py: exercises the queue protocol without numpy or the pipeline."""
import os
import sys
import time

from edge_research.utils.parallel_queue import EXIT_MEMORY, QueueDir, parse_worker_args, worker_loop


def main() -> int:
    a = parse_worker_args()
    q = QueueDir(a.queue_dir)
    spec = q.load_spec()
    fail_marker = spec.get("memory_fail_marker")          # an item listed in memory_fail_keys raises MemoryError ONCE (the marker file remembers it)

    def compute(item):
        if spec.get("crash_key") == item["key"]:
            raise RuntimeError("toy crash")
        if fail_marker and item["key"] in spec.get("memory_fail_keys", []) and not os.path.exists(os.path.join(fail_marker, item["key"])):
            open(os.path.join(fail_marker, item["key"]), "w").close()
            raise MemoryError("toy memory")
        time.sleep(float(spec.get("sleep", 0.05)))
        return {"key": item["key"], "worker": a.worker_id, "threads": a.threads, "cap": a.ram_cap_gb, "omp": os.environ.get("OMP_NUM_THREADS")}

    try:
        worker_loop(q, compute, a.worker_id, max_items=a.max_items or None, deadline=a.deadline or None)
    except MemoryError:
        return EXIT_MEMORY
    return 0


if __name__ == "__main__":
    sys.exit(main())
