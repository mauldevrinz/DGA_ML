#!/bin/bash
#
# load_deploy_kv260.sh — Load the deploy_kv260 bitstream (SNN, RF, SVM) onto Kria KV260
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BIT_FILE="$SCRIPT_DIR/deploy_kv260/hardware/snn_final_wrapper.bit"
BIN_FILE="$SCRIPT_DIR/deploy_kv260/hardware/snn_final_wrapper.bin"
DTBO_FILE="$SCRIPT_DIR/dga_kv260.dtbo"
FIRMWARE_DIR="/lib/firmware/xilinx/dga_kv260"
FIRMWARE_NAME="dga_kv260"

echo "=== DGA KV260 FPGA Loader (SNN + RF + SVM) ==="

if [ ! -f "$BIN_FILE" ]; then
    echo "[1/4] Converting .bit -> .bin ..."
    python3 "$SCRIPT_DIR/convert_bit_to_bin.py" "$BIT_FILE" "$BIN_FILE"
else
    echo "[1/4] .bin file already exists, skipping conversion."
fi

if [ ! -f "$DTBO_FILE" ]; then
    echo "[2/4] Compiling device-tree overlay ..."
    dtc -@ -O dtb -o "$DTBO_FILE" "$SCRIPT_DIR/dga_kv260.dts"
else
    echo "[2/4] .dtbo already exists, skipping compilation."
fi

echo "[3/4] Installing firmware to $FIRMWARE_DIR ..."
mkdir -p "$FIRMWARE_DIR"
cp "$BIN_FILE" "$FIRMWARE_DIR/${FIRMWARE_NAME}.bin"
cp "$DTBO_FILE" "$FIRMWARE_DIR/${FIRMWARE_NAME}.dtbo"
cat > "$FIRMWARE_DIR/shell.json" << 'EOF'
{
    "shell_type" : "XRT_FLAT",
    "num_slots": "1"
}
EOF

echo "[4/4] Loading dga_kv260 accelerator via xmutil ..."
xmutil unloadapp 2>/dev/null || true
xmutil loadapp "$FIRMWARE_NAME"
echo "Done! SNN@0xA0000000, RF@0xA0010000, SVM@0xA0020000 active."
