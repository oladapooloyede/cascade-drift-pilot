#!/usr/bin/env python3
"""Minimal Kubernetes API calls for run_followup.sh (standard library only; uses
the pod's service-account token, so the Job needs no `oc` binary).

  k8s.py job-state NAME          print Complete | Failed | Running | Missing
  k8s.py delete-isvc NAME        delete an InferenceService (no error if absent)
  k8s.py create-isvc FILE.json   create an InferenceService (no error if it exists)
  k8s.py wait-isvc NAME SECONDS  exit 0 once Ready, 1 on timeout
"""
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request

SA = "/var/run/secrets/kubernetes.io/serviceaccount/"
NS = os.environ.get("NS") or open(SA + "namespace").read().strip()
API = "https://kubernetes.default.svc"
ISVC = f"/apis/serving.kserve.io/v1beta1/namespaces/{NS}/inferenceservices"


def call(method, path, body=None):
    req = urllib.request.Request(
        API + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": "Bearer " + open(SA + "token").read(),
                 "Content-Type": "application/json"})
    ctx = ssl.create_default_context(cafile=SA + "ca.crt")
    with urllib.request.urlopen(req, context=ctx, timeout=60) as r:
        return json.load(r)


def job_state(name):
    try:
        job = call("GET", f"/apis/batch/v1/namespaces/{NS}/jobs/{name}")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return "Missing"
        raise
    conds = {c["type"]: c["status"] for c in job.get("status", {}).get("conditions", [])}
    if conds.get("Complete") == "True":
        return "Complete"
    if conds.get("Failed") == "True":
        return "Failed"
    return "Running"


def isvc_ready(name):
    try:
        isvc = call("GET", f"{ISVC}/{name}")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    return any(c["type"] == "Ready" and c["status"] == "True"
               for c in isvc.get("status", {}).get("conditions", []))


def main(argv):
    cmd = argv[0]
    if cmd == "job-state":
        print(job_state(argv[1]))
    elif cmd == "delete-isvc":
        try:
            call("DELETE", f"{ISVC}/{argv[1]}")
            print(f"deleted InferenceService {argv[1]}", flush=True)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
    elif cmd == "create-isvc":
        body = json.load(open(argv[1]))
        try:
            call("POST", ISVC, body)
            print(f"created InferenceService {body['metadata']['name']}", flush=True)
        except urllib.error.HTTPError as e:
            if e.code != 409:
                raise
    elif cmd == "wait-isvc":
        deadline = time.time() + int(argv[2])
        while time.time() < deadline:
            if isvc_ready(argv[1]):
                print(f"{argv[1]} ready", flush=True)
                return 0
            time.sleep(20)
        return 1
    else:
        sys.exit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
