param(
  [Parameter(Position=0)][ValidateSet("help","venv","install","install-core","test","train","pipeline","infer","viz","clean")]
  [string]$Task = "help"
)

$VenvPy = ".venv\Scripts\python"
$VenvPip = ".venv\Scripts\pip"

function Ensure-Venv {
  if (-not (Test-Path ".venv")) {
    python -m venv .venv
    & $VenvPy -m pip install -U pip
  }
}

switch ($Task) {
  "help" {
    Write-Host "Tasks:";
    " ven venv           Create virtual environment"
    " install            Install requirements.txt"
    " install-core       Install minimal core deps (CPU demo)"
    " test               Run tests"
    " train              Train with base config"
    " pipeline           Run end-to-end pipeline (quick CPU demo)"
    " infer              3D reconstruction from checkpoint"
    " viz                Visualize saved 3D outputs"
    " clean              Remove logs/outputs/checkpoints"
    break
  }
  "venv" {
    Ensure-Venv
    break
  }
  "install" {
    Ensure-Venv
    & $VenvPip install -r requirements.txt
    break
  }
  "install-core" {
    Ensure-Venv
    & $VenvPip install numpy scikit-learn matplotlib opencv-contrib-python torch torchvision
    break
  }
  "test" {
    Ensure-Venv
    try { & $VenvPy -m pytest -q } catch { & $VenvPy -m unittest discover -s tests -p "test_*.py" }
    break
  }
  "train" {
    Ensure-Venv
    & $VenvPy train_hsi_gaussian.py --config hsi_gaussian/configs/base_config.yaml
    break
  }
  "pipeline" {
    Ensure-Venv
    & $VenvPy run_pipeline.py --config hsi_gaussian/configs/quick_cpu.yaml --epochs 1
    break
  }
  "infer" {
    Ensure-Venv
    & $VenvPy inference_3d.py --checkpoint logs/checkpoints/best_model.pt --config hsi_gaussian/configs/base_config.yaml --data sample_data --output outputs/reconstruction
    break
  }
  "viz" {
    Ensure-Venv
    & $VenvPy visualize_3d.py --input outputs/reconstruction
    break
  }
  "clean" {
    if (Test-Path logs) { Remove-Item -Recurse -Force logs }
    if (Test-Path outputs) { Remove-Item -Recurse -Force outputs }
    if (Test-Path hloc_workspace) { Remove-Item -Recurse -Force hloc_workspace }
    Get-ChildItem -Path . -Filter *.pt -File -Recurse | Remove-Item -Force -ErrorAction SilentlyContinue
    break
  }
}

