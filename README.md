# VR Body Tracking System

Full-body tracking para VRChat usando OpenVINO en Intel Arc GPU.

## Setup

```bash
pip install -r requirements.txt
```

## Descargar modelo

1. Descarga MoveNet Thunder desde [TensorFlow Hub](https://tfhub.dev/google/movenet/singlepose/thunder/4)
2. Convierte a OpenVINO IR:
```bash
mo --input_model movenet_thunder.tflite --output_dir models/
```

## Uso

```bash
python src/main.py
```

## Configuración

Edita `config.yaml` para ajustar:
- `camera.device_id`: ID de tu cámara/Iriun
- `output.osc.port`: Puerto OSC (default 9000 para VRChat)
