#!/bin/bash
# Fix flashinfer CUDA version mismatch
# Run this on your runtime machine

set -e

echo "=========================================="
echo "FlashInfer Reinstallation for CUDA 12.8"
echo "=========================================="

# Check current versions
echo -e "\n[1] Current environment:"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}')"
python -c "import flashinfer; print(f'flashinfer: {flashinfer.__version__}')" 2>/dev/null || echo "flashinfer not installed"

# Uninstall old flashinfer
echo -e "\n[2] Uninstalling old flashinfer..."
python -m pip uninstall flashinfer flashinfer-python flashinfer-cubin flashinfer-jit-cache -y 2>/dev/null || true

# Install flashinfer for CUDA 12.8
echo -e "\n[3] Installing flashinfer for CUDA 12.8..."
python -m pip install flashinfer-python
python -m pip install flashinfer-cubin
python -m pip install flashinfer-jit-cache --index-url https://flashinfer.ai/whl/cu128

# Verify installation
echo -e "\n[4] Verifying installation..."
python -c "import flashinfer; print(f'✓ flashinfer: {flashinfer.__version__}')"

echo -e "\n=========================================="
echo "Installation complete!"
echo "Now you can run your experiment again."
echo "=========================================="
