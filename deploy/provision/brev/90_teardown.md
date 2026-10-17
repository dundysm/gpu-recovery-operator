# Stop billing
- Pause (keeps disk, stops GPU billing on stoppable types): `brev stop <instance>`
- Delete when done: `brev delete <instance>`
- Check nothing is running: `brev ls`
- On-box only (does NOT stop billing): `docker rm -f gro-vllm`, `/usr/local/bin/k3s-uninstall.sh`
