#!/usr/bin/env python3
"""Complete a registered LongCat-CFM URGENT run and collect all metrics."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import time

from watch_urgent_single_eval import read, save, ready, submit, job_status, collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    output = Path(plan["output"])
    state_path = output / "evaluation_state.json"
    lock = (output / "evaluation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = read(state_path) if state_path.exists() else {"jobs": {}, "started_at": time.time()}
    for job in state["jobs"].values():
        if "job_id" not in job:
            raise RuntimeError("Unresolved submission; inspect state before restarting")
    deadline, next_status = time.time() + 24*3600, 0
    try:
        while time.time() < deadline:
            metadata_path = output / "inference_meta.json"
            inference = read(metadata_path) if metadata_path.exists() else {}
            if inference.get("status") == "error":
                raise RuntimeError(f"Inference failed: {inference.get('error')}")
            completed = inference.get("status") == "complete" and ready(plan)
            state["status"] = "evaluating" if completed else "waiting_for_inference"
            if completed:
                if inference.get("semantic_source") != "noisy_longcat_semantic" or inference.get("clean_reference_used"):
                    raise ValueError("Unexpected semantic condition source")
                submit(plan, state, state_path, "quality")
                if not state.get("quality_path_verified"):
                    job = state["jobs"]["quality"]["job_id"]
                    response = subprocess.run(["vc", "logs", "--task", job+"-master-0", "--lines", "40"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
                    (output/"quality_task.log").write_text(response.stdout)
                    state["quality_path_verified"] = response.returncode == 0 and "[DNSMOS]" in response.stdout
                if state.get("quality_path_verified"):
                    submit(plan, state, state_path, "asr")
                result = collect(plan)
                if result:
                    result.update(semantic_source="noisy_longcat_semantic", clean_reference_used=False,
                                  inference_job=plan["inference_job"], jobs=state["jobs"])
                    save(output / "metrics_summary.json", result)
                    state.update(status="complete", updated_at=time.time())
                    save(state_path, state)
                    print("ALL_LONGCAT_URGENT_METRICS_COMPLETE", result["scores"], flush=True)
                    return
            if time.time() >= next_status:
                state["inference_status"] = job_status(plan["inference_job"], output)
                if state["inference_status"] == "Completed" and not completed:
                    raise RuntimeError("Inference completed without valid output")
                for key, job in state["jobs"].items():
                    job["status"] = job_status(job["job_id"], output)
                    response = subprocess.run(["vc", "logs", "--task", job["job_id"]+"-master-0", "--lines", "80"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
                    (output/(key+"_task.log")).write_text(response.stdout)
                next_status = time.time()+180
            state["updated_at"] = time.time()
            save(state_path, state)
            print(state["status"], {k:v.get("job_id") for k,v in state["jobs"].items()}, flush=True)
            time.sleep(20)
        raise TimeoutError("Evaluation controller exceeded 24 hours")
    except Exception as exc:
        state.update(status="error", error=repr(exc), updated_at=time.time())
        save(state_path, state)
        raise


if __name__ == "__main__":
    main()
