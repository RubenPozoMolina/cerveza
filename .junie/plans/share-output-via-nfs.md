---
sessionId: session-261217-184558-1m3q
---

# Requirements

### Overview & Goals
Share the folder `/home/rpozo/workspace/cerveza/output` (generated images and videos) from this machine (Ubuntu 24.04 arm64, IP `192.168.0.124`, interface `enP7s7`) over NFS so another machine on the LAN can mount it.

### Scope
**In scope**
- Install and enable the NFS server on this machine.
- Export `output/` **read-only** to the subnet `192.168.0.0/24`.
- Open NFS in the firewall (ufw is active) for that subnet only.
- Commands to mount and verify from the client machine.

**Out of scope**
- Write access from the client.
- Changes to repository files (no script, no README change). The user will run the commands directly in a console; they are delivered in the final answer.
- NFS authentication with Kerberos.

### Functional Requirements
- From any host in `192.168.0.0/24`, `mount -t nfs 192.168.0.124:/home/rpozo/workspace/cerveza/output /mnt/cerveza_output` succeeds.
- Files are readable by the client regardless of its local uid; writes are rejected (`ro`).
- Export survives reboots (`/etc/exports` + enabled `nfs-server` service).

### Non-Functional Requirements
- Only the LAN subnet can reach NFS (ufw rule restricted to `192.168.0.0/24`).
- Only NFSv4 port `2049/tcp` needs to be open.

# Technical Design

### Current Implementation
- Host: Ubuntu 24.04.5, user `rpozo` (uid/gid 1000), IP `192.168.0.124/24`.
- Only the NFS client is installed (`nfs-common`); `nfs-kernel-server` is missing and `/etc/exports` does not exist.
- `output/` is owned by `rpozo:rpozo`, mode `775`, contains `clips/`, `*.mp4`, `*.png`; it is git-ignored.
- `/home/rpozo` is `drwxrwxr--` (no traverse for others). The NFS server runs as root and resolves the export path itself, so this is not a blocker.
- `ufw` is active, so port 2049 must be allowed explicitly.
- `sudo` requires a password, so the agent cannot apply the changes; the user runs them.

### Key Decisions
- **Export the directory directly** (no bind mount): simplest; only one path to maintain.
- **Options** `ro,sync,no_subtree_check,all_squash,anonuid=1000,anongid=1000`: read-only, and every client user is mapped to uid 1000 so files (mode 644/664) are readable whatever the client uid.
- **NFSv4 only through port 2049** with a ufw rule limited to `192.168.0.0/24`.
- Documentation is delivered in the chat, not in the repo (user request).

### Proposed Changes (commands for the user)
**Server (this machine)**
```bash
sudo apt update && sudo apt install -y nfs-kernel-server

echo '/home/rpozo/workspace/cerveza/output 192.168.0.0/24(ro,sync,no_subtree_check,all_squash,anonuid=1000,anongid=1000)' | sudo tee -a /etc/exports

sudo exportfs -ra
sudo systemctl enable --now nfs-server

sudo ufw allow from 192.168.0.0/24 to any port 2049 proto tcp

# verify
sudo exportfs -v
sudo systemctl status nfs-server --no-pager
```

**Client (other machine, Debian/Ubuntu)**
```bash
sudo apt install -y nfs-common
sudo mkdir -p /mnt/cerveza_output
sudo mount -t nfs4 192.168.0.124:/home/rpozo/workspace/cerveza/output /mnt/cerveza_output
ls -l /mnt/cerveza_output

# persistent mount (add to /etc/fstab)
# 192.168.0.124:/home/rpozo/workspace/cerveza/output  /mnt/cerveza_output  nfs4  ro,_netdev,nofail,x-systemd.automount  0  0
```

### Architecture Diagram
```mermaid
graph LR
  C[Client 192.168.0.x] -->|NFSv4 tcp 2049| F[ufw allow 192.168.0.0/24]
  F --> S[nfs-kernel-server on 192.168.0.124]
  S --> E[/etc/exports ro]
  E --> O[/home/rpozo/workspace/cerveza/output]
```

### Risks
- **Static IP**: if `192.168.0.124` changes (DHCP), the client mount breaks; suggest a DHCP reservation or hostname.
- **Duplicate export line** if the command is run twice; check `/etc/exports` before re-appending.
- **Active generation**: files being written by the pipeline may appear partial on the client; read-only avoids corruption.
- **Client mount failures** are usually the firewall or NFSv3 clients; use `-t nfs4`.
- Removing the folder or recreating `output/` changes the inode; run `sudo exportfs -ra` and remount.

# Testing

### Validation Approach
The agent cannot use sudo, so validation is done by the user with the commands below.

### Key Scenarios
- Server: `sudo exportfs -v` lists the path with `192.168.0.0/24(ro,...)`; `systemctl is-active nfs-server` returns `active`; `ss -tln | grep 2049` shows the listener.
- Client: `showmount` is not needed for v4; `mount ... && ls /mnt/cerveza_output` shows `clips`, `monk_transition.mp4`, etc.; playing an `.mp4` works.

### Edge Cases
- Write attempt from the client (`touch /mnt/cerveza_output/x`) fails with `Read-only file system`.
- A host outside `192.168.0.0/24` cannot connect (ufw / export denies it).
- After reboot of the server, the export is still available.

# Delivery Steps

###   Step 1: Install NFS server and export output/ read-only
This machine runs nfs-kernel-server and exports `output/` read-only to 192.168.0.0/24.

- Install `nfs-kernel-server` with apt.
- Append the export line to `/etc/exports` with `ro,sync,no_subtree_check,all_squash,anonuid=1000,anongid=1000`.
- Apply it with `sudo exportfs -ra` and enable the service with `sudo systemctl enable --now nfs-server`.
- Check with `sudo exportfs -v` and `systemctl status nfs-server`.

###   Step 2: Open firewall for the LAN subnet
Port 2049/tcp is reachable only from 192.168.0.0/24.

- Run `sudo ufw allow from 192.168.0.0/24 to any port 2049 proto tcp`.
- Confirm the rule with `sudo ufw status numbered` and that `ss -tln` shows port 2049 listening.

###   Step 3: Mount and verify from the client machine
The other machine can see the contents of output/ and cannot write to it.

- On the client install `nfs-common`, create `/mnt/cerveza_output` and mount with `-t nfs4 192.168.0.124:/home/rpozo/workspace/cerveza/output`.
- Check `ls -l` and play a video; check that `touch` fails with a read-only error.
- Optionally add the persistent `/etc/fstab` line with `ro,_netdev,nofail,x-systemd.automount`.
- Deliver all commands to the user in the final answer (no repository files are changed).