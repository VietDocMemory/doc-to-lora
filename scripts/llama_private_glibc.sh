#!/usr/bin/env bash
# Let the llama.cpp release run where glibc is older than 2.38 (the cluster has Ubuntu 22.04, glibc 2.35).
#   bash scripts/llama_private_glibc.sh LLAMA_TOOLS_DIR GLIBC_TGZ GLIBC_DIR
# GLIBC_TGZ holds the libraries of Ubuntu 24.04's libc6, libstdc++6, libgcc-s1 and libgomp1 in one flat folder.
# Only llama-server uses them. GLIBC_DIR must be outside LLAMA_TOOLS_DIR, which ends up in LD_LIBRARY_PATH.
set -euo pipefail
tools=$(realpath "$1") bundle=$2 glibc=$(realpath -m "$3")
server=$(find "$tools" -name llama-server -type f -print -quit)
bin=$(dirname "$server")
mkdir -p "$glibc"
tar -xzf "$bundle" -C "$glibc"
[[ -f $bin/llama-server.bin ]] || mv "$server" "$bin/llama-server.bin"
# The loader sits beside the backends, because llama.cpp looks for them next to /proc/self/exe.
cp "$glibc/ld-linux-x86-64.so.2" "$bin/llama-loader"
chmod +x "$bin/llama-loader"
libs=$(find "$tools" -name '*.so*' -printf '%h\n' | sort -u | paste -sd:)
cat > "$server" <<EOF
#!/bin/bash
run=("$bin/llama-loader" --library-path "$glibc:$libs:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu" "$bin/llama-server.bin")
# Without this check a missing CUDA driver would mean a very slow run on the CPU.
if [[ " \$* " == *" -m "* ]] && ! "\${run[@]}" --list-devices 2>&1 | grep -q 'CUDA[0-9]'; then
    echo "llama-server sees no CUDA device" >&2
    exit 1
fi
exec "\${run[@]}" "\$@"
EOF
chmod +x "$server"
"$server" --version
