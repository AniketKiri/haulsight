# Plan: the same benchmark on one ARM and one x86 cloud server

Status: **plan only. Nothing has been created.** Run it only after approval, on the **personal AWS account**, never a university one.

## What it answers
Does the compressed model run as INT8 on ARM, how accurate is it there, and how fast, next to an x86 server of the same size? The result fills the "ARM cloud CPU: not measured yet" row on the dashboard's Compute tab. It says nothing about speed on a small device, power or heat.

## Servers (region eu-west-2, London)
| Role | Instance | CPU | vCPU / memory | On-demand Linux price |
|---|---|---|---|---|
| ARM | c7g.large | AWS Graviton3 | 2 / 4 GiB | $0.0859 per hour |
| x86 | c7i.large | Intel Xeon Scalable (Sapphire Rapids) | 2 / 4 GiB | $0.10605 per hour |

Both are the same family (compute-optimised, 7th generation) and the same size. Each gets a 20 GB gp3 disk ($0.0928 per GB-month) and one public IPv4 address ($0.005 per hour). Prices come from the AWS Price List files for eu-west-2: EC2 published 2026-12-22 21:49 UTC and VPC published 2026-12-14 17:14 UTC, read on 2026-12-23. **Check them again on the day.**

## Expected cost (cap of 3 hours per server)
| Item | Working | Cost |
|---|---|---|
| c7g.large | 3 h × $0.0859 | $0.26 |
| c7i.large | 3 h × $0.10605 | $0.32 |
| 2 disks of 20 GB gp3 | 2 × 20 × $0.0928 × 3 h ÷ 730 h | $0.02 |
| 2 public IPv4 | 2 × 3 h × $0.005 | $0.03 |
| **Total** | | **about $0.62** |

Risk: if both servers were accidentally left running for a whole day, the cost would be about $4.97 (2.06 + 2.55 + 0.24 + 0.12). Two safeguards cover this. A budget alert at $5 is set before anything else is created. Each server also runs `sudo shutdown -h +180` at boot. Downloading a few KB of results files is not priced here.

## Steps
1. **Confirm the account.** Use a separate CLI profile, `aws --profile personal sts get-caller-identity`. Stop unless the account ID is the personal one and the account belongs to no organisation (`aws organizations describe-organization` must fail with AWSOrganizationsNotInUseException).
2. **Budget alert.** Create a $5 monthly cost budget that emails the personal address. Check the AWS Budgets pricing page first.
3. **Access.** Create a new key pair `haulsight-bench` and a security group `haulsight-bench` that allows SSH only from the current public IP. Tag every resource `Project=haulsight-bench`.
4. **Launch.** Start one c7g.large (Ubuntu 24.04 LTS arm64 AMI) and one c7i.large (Ubuntu 24.04 LTS x86_64 AMI). Give each a 20 GB gp3 disk set to DeleteOnTermination=true, and put `shutdown -h +180` in the user data.
5. **Copy the same inputs to both.** Copy the repo at one clean commit, plus the INT8 and FP32 OpenVINO folders from `runs/detect/runs/fish/weights`. On each server, check them against the model sha256 recorded in `results/trust/baseline.json`. Then copy the 100 timing images and the 1,500 test images (Fishnet, CC BY-SA 4.0) with `scp`.
6. **Install.** Install Docker and build `docker/Dockerfile` natively on each server, with the same OpenVINO version as the laptop (2026.5.1). For the accuracy step, set up a Python venv with the repo's pinned requirements.
7. **Run, nothing else running at the same time:**
   - `docker/bench.py` with no limits, and again with `--cpus=1 --memory=1g --memory-swap=1g --network none`, at 640 px, 1 thread, 5 runs of 100 images, as on the laptop.
   - `python -m haulsight.trust.baseline --accuracy-only` with the OpenVINO models on CPU, written to new files `baseline_accuracy_arm.json` and `baseline_accuracy_x86.json`.
   - The same timing for the FP32 OpenVINO model, so the INT8 speed-up is measured on each machine.
8. **Collect.** Use `scp` to bring back the JSON results, `lscpu`, `uname -a`, the OpenVINO version and the INT8 check below. Add them as new results files; nothing existing is overwritten.
9. **Delete everything** (see below), then rebuild the dashboard. The ARM row shows the new numbers only if they come from these files.

## How INT8 is confirmed on ARM
OpenVINO can quietly run an INT8 model in a higher precision on ARM, so speed alone does not prove INT8. On each server:
- After `core.compile_model(model, "CPU")`, read `compiled.get_runtime_model()` and count, for every operation, the `runtimePrecision` in its runtime info. Save the counts by precision (i8/u8 against f16/f32) to `int8_check_<arch>.json`. INT8 is confirmed only if the convolution and matmul layers report i8/u8.
- Record `compiled.get_property("INFERENCE_PRECISION_HINT")` and `EXECUTION_DEVICES`.
- Accuracy: INT8 mAP50 on ARM should match the laptop INT8 run (0.508 seen / 0.340 unseen, `baseline_accuracy_clean.json`). Report any difference as measured, without explaining it away.
- If ARM does not run INT8, the dashboard says exactly that and gives the measured speed under the precision it did use.

## Deletion and check
1. Terminate both instances. Their disks are deleted with them because DeleteOnTermination=true.
2. Delete the key pair (in AWS and the local .pem) and the security group.
3. Check that nothing tagged `Project=haulsight-bench` is left in eu-west-2:
   - `aws ec2 describe-instances` shows only terminated instances.
   - `describe-volumes`, `describe-addresses`, `describe-security-groups` and `describe-key-pairs` return nothing.
   - `aws resourcegroupstaggingapi get-resources --tag-filters Key=Project,Values=haulsight-bench` returns nothing.
4. Next day, check Cost Explorer for eu-west-2 and confirm the charge is in line with the estimate. Keep the budget alert running for one more month, then delete it.
