# Plan: the same benchmark on one ARM and one x86 cloud server

Status: **plan only. Nothing has been created.** Run it only after approval, on the **personal AWS account**, never a university one.

## What it answers, and what it does not
- **Does the compressed model run as INT8 on ARM?** This is checked from OpenVINO's per-layer precision report.
- **Do the laptop, the x86 server and the ARM server give the same detections on the same public images?** This compares the number of boxes, the class, the confidence difference and the box overlap.
- **How long does each image take** on ARM and on x86 of the same size?

**Accuracy on ARM is not measured.** No labelled test images leave the laptop, because they can show crew. The only images uploaded are ones already public in the repo, and those have boxes and captions drawn on them. The results can show only that the machines agree with one another. They cannot show how often a machine is right, and the dashboard will not say they do. The result also says nothing about speed on a small device, power or heat.

## What is uploaded
- The code at one clean commit.
- The INT8 and FP32 OpenVINO model folders. Before running, check them against the model sha256 recorded in `results/trust/baseline.json`.
- **Only images already public on main.** These are the 25 frames of `results/showcase/clip.gif`, extracted to PNG on the laptop, plus `results/showcase/examples.jpg`, `examples_more.jpg`, `examples_right.jpg`, `examples_wrong.jpg` and `clip_frames.jpg`. All are Fishnet, CC BY-SA 4.0, with people blurred by labels, a second detector and by hand. Before uploading, check the file list against `git ls-tree origin/main` and compare the bytes or frames.
- Nothing from `data/`: no test, validation or training images and no private gallery. Never `event_clip.gif` or the full notebook.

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

## Before the run, on the laptop (nothing in the cloud)
1. Write `compare_detections.py`. For each image and machine it saves every detection at confidence 0.25 or more: class, confidence and box. It then compares each machine with the laptop:
   - the number of boxes per image
   - boxes matched one to one at IoU 0.5 or more, then the share of matched boxes with the same class
   - the absolute confidence difference (median and largest)
   - the box overlap (median and lowest IoU)
   - boxes found on one machine but not the other, listed one by one
2. Run it on the laptop for INT8 and FP32 to create the reference files. Time the same public images with `docker/bench.py`, so all three machines are timed on the same inputs. The laptop's earlier timings used validation images, so they are not comparable with these.

## Steps in the cloud
1. **Confirm the account.** Use a separate CLI profile, `aws --profile personal sts get-caller-identity`. Stop unless the account ID is the personal one and the account belongs to no organisation (`aws organizations describe-organization` must fail with AWSOrganizationsNotInUseException).
2. **Budget alert.** Create a $5 monthly cost budget that emails the personal address. Check the AWS Budgets pricing page first.
3. **Access.** Create a new key pair `haulsight-bench` and a security group `haulsight-bench` that allows SSH only from the current public IP. Tag every resource `Project=haulsight-bench`.
4. **Launch.** Start one c7g.large (Ubuntu 24.04 LTS arm64 AMI) and one c7i.large (Ubuntu 24.04 LTS x86_64 AMI). Give each a 20 GB gp3 disk set to DeleteOnTermination=true, and put `shutdown -h +180` in the user data.
5. **Upload** only the files listed under "What is uploaded", with `scp`. Check the model hashes on each server.
6. **Install.** Install Docker and build `docker/Dockerfile` natively on each server, with the same OpenVINO version as the laptop (2026.5.1).
7. **Run, nothing else running at the same time:**
   - The INT8 precision report (below) to `int8_check_<arch>.json`.
   - `compare_detections.py` for INT8 and FP32 to `detections_<arch>.json`.
   - `docker/bench.py` on the public images, with no limits, and again with `--cpus=1 --memory=1g --memory-swap=1g --network none`, at 640 px, 1 thread, 5 runs, for INT8 and FP32.
8. **Collect.** Use `scp` to bring back the JSON results, `lscpu`, `uname -a` and the OpenVINO version. Add them as new results files; nothing existing is overwritten.
9. **Delete everything** (see below). Then compare with the laptop reference and rebuild the dashboard. The ARM row reads "agreement with the laptop on public images" and the measured times, never "accuracy".

## How INT8 is confirmed on ARM
OpenVINO can quietly run an INT8 model in a higher precision on ARM, so speed alone does not prove INT8.
- After `core.compile_model(model, "CPU")`, read `compiled.get_runtime_model()` and count, for every operation, the `runtimePrecision` in its runtime info. Save the counts by precision (i8/u8 against f16/f32), with the layer names, to `int8_check_<arch>.json`. Do the same on the laptop and on x86.
- INT8 is confirmed only if the convolution and matmul layers report i8/u8.
- Also record `compiled.get_property("INFERENCE_PRECISION_HINT")` and `EXECUTION_DEVICES`.
- If ARM does not run INT8, the dashboard says exactly that and gives the measured speed and agreement under the precision it did use.

## Deletion and check
1. Terminate both instances. Their disks are deleted with them because DeleteOnTermination=true.
2. Delete the key pair (in AWS and the local .pem) and the security group.
3. Check that nothing tagged `Project=haulsight-bench` is left in eu-west-2:
   - `aws ec2 describe-instances` shows only terminated instances.
   - `describe-volumes`, `describe-addresses`, `describe-security-groups` and `describe-key-pairs` return nothing.
   - `aws resourcegroupstaggingapi get-resources --tag-filters Key=Project,Values=haulsight-bench` returns nothing.
4. Next day, check Cost Explorer for eu-west-2 and confirm the charge is in line with the estimate. Keep the budget alert running for one more month, then delete it.
